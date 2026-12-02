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
#   rawpc4_top<N>_s<s>  for each N of --pc-pools and each draw s < --pc-draws: a random 4d subspace inside the
#                    span of the layer's top N token PCs (a Gaussian (4, N) matrix times the N PCs,
#                    orthonormalized), with the prose top-10 PCs and both planes (periodic4_perp) projected
#                    out and the basis re-orthonormalized, so the ablation leaves the prose code and both
#                    planes untouched. Token PCs (raw PCs): the eigenvectors of the per-layer covariance of the
#                    token activations around their own mean, accumulated in a first, clean pass over the test
#                    documents (non-newline tokens from line 3 on), or, with --pc-docs N, over N other documents
#                    drawn as the test documents of factor 8 are (widths 16, 24, ..., 64, whatever --factor is,
#                    so that the controls are the same subspaces for every factor) from
#                    random.Random(--pc-docs-seed). With --pc-center centroid-mean, the
#                    eigenvectors of the second moment around the hex centroid mean instead, as for the tokpc
#                    controls of run_fixed_width.py (named tokpc4_top<N>_s<s>); that matrix also holds the
#                    offset between the tokens' mean and the hex centroid mean, whose documents mix lowercase and
#                    uppercase. Each (N, s) has its own generator, np.random.default_rng(
#                    [--pc-seed, N, s]), drawn from at every layer in turn, so a control does not depend on
#                    the other pools or draws run with it. None by default.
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
# --hex-centroids, --prose-centroids and --model replace those paths and the Hugging Face model with local files.
# --subspaces takes the three planes and the centering point from another fit (a subspaces file of
# periodic_ablation/fit_by_documents.py).
# Outputs, in data/variable_width/:
#   results.npz, summary.json                        --factor 8 (default)
#   results_factor<k>.npz, summary_factor<k>.json    --factor k
#   with --tag T, results<...>T.npz and summary<...>T.json
# results*.npz holds one record per non-newline token (doc, line, count, width, newline_next,
# next_token_length: the characters of the token that comes next) and, per run, the probability of a
# newline next (p_clean and p_<condition>) and the log-probability of the token that actually comes next
# (logp_clean and logp_<condition>, log-softmax in float32). summary*.json also holds, per run, the loss on the
# newline where one came (nats per newline) and on the hex token that came next (nats per character), lines 3 on. With --pc-pools, summary*.json also holds, per
# condition, the share of the tokens' second moment around the hex centroid mean that it contains
# (activation_share = tr(V C V^T) / tr(C)), and for the token-PC controls the share of the drawn basis that
# survived the projection, the share of the hex centroids' variance across counts they contain, and their
# overlap with both planes (zero by construction); means over layers 6-36.
#
# Usage, from the repo root. Needs a GPU; one to two minutes of forward passes per factor once the
# model is loaded.
#   uv run hex_periodic_ablations/run_variable_width.py --pc-pools 50 --pc-draws 10 --pc-docs 1600      (the blog figure)
#   uv run hex_periodic_ablations/run_variable_width.py --factor 7 --pc-pools 50 --pc-draws 10 --pc-docs 1600
#                                                         (also 9 and 10: the factors figure)
#   uv run hex_periodic_ablations/run_variable_width.py --pc-pools 10 20 50 100 --pc-draws 3 --tag _tokpc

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
parser.add_argument("--pc-pools", type=int, nargs="*", default=[],
                    help="token-PC controls: random 4d subspaces inside the top N token PCs, for each N given")
parser.add_argument("--pc-draws", type=int, default=1, help="draws per pool of token PCs")
parser.add_argument("--pc-seed", type=int, default=1)
parser.add_argument("--pc-center", choices=["token-mean", "centroid-mean"], default="token-mean",
                    help="token PCs of the covariance around the tokens' own mean (raw PCs, rawpc4_*) or of the second "
                         "moment around the hex centroid mean (as run_fixed_width.py, tokpc4_*)")
parser.add_argument("--tag", default="", help="appended to the output file names")
parser.add_argument("--stats-only", action="store_true", help="stop after printing the token-PC controls' statistics")
parser.add_argument("--subspaces", default=None,
                    help="take the three planes (period8_perp, period4_perp, both_perp as periodic4_perp) and the centering "
                         "point (mean_L) from this subspaces file (periodic_ablation/fit_by_documents.py) instead of fitting "
                         "them from --hex-centroids")
parser.add_argument("--pc-docs", type=int, default=0,
                    help="take the token PCs from this many other documents (widths 16, 24, ..., 64 whatever --factor is), "
                         "in place of the test documents")
parser.add_argument("--pc-docs-seed", type=int, default=1, help="seed of the --pc-docs documents")
parser.add_argument("--model", default="google/gemma-2-9b", help="Hugging Face name or a local folder")
parser.add_argument("--hex-centroids", default=None, help="default: hex_periodic/data/fourier/hex/google--gemma-2-9b/data.npz")
parser.add_argument("--prose-centroids", default=None,
                    help="default: prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz")
args = parser.parse_args()
torch.set_grad_enabled(False)

WIDTHS = [args.factor * m for m in range(2, 9)]   # factor 8: 16, 24, ..., 64
CHARACTERS = "0123456789abcdef"
LAYERS = list(range(6, 37))
HERE = Path(__file__).resolve().parent
out_dir = HERE / "data" / "variable_width"
out_dir.mkdir(parents=True, exist_ok=True)
suffix = ("" if args.factor == 8 else f"_factor{args.factor}") + args.tag

# ── Subspaces (same fit as run_fixed_width_unprojected.py) ──
cent = np.load(args.hex_centroids or HERE.parent / "hex_periodic" / "data" / "fourier" / "hex" / "google--gemma-2-9b" / "data.npz")
hex_centroids = cent["mean_activations"].astype(np.float64)          # (42 layers, 64 counts, 3584)
t = cent["counts"].astype(float)                                      # 12..75
assert t.tolist() == list(range(12, 76))
d_model = hex_centroids.shape[2]
pz = np.load(args.prose_centroids or HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-centroids-c10to150-w160.npz")
prose_centroids = (pz["sums"].sum(0)[:, 10:151] / pz["counts"].sum(0)[None, 10:151, None]).astype(np.float64)  # (42, 141, 3584)

CONDITIONS = ["periodic4_perp", "period8_perp", "period4_perp", "random4_perp"]
bases = {name: {} for name in CONDITIONS}
hex_mean = {}
prose_pcs_by_layer = {}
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
    prose_pcs_by_layer[L] = prose_pcs
    for name in ["periodic4", "period8", "period4", "random4"]:
        V = planes[name] - (planes[name] @ prose_pcs.T) @ prose_pcs
        bases[name + "_perp"][L] = np.linalg.qr(V.T)[0].T
    rms = lambda V: np.sqrt(((Xc @ V.T) ** 2).sum(axis=1).mean())
    perp_retained[L] = float(rms(bases["periodic4_perp"][L]) / rms(planes["periodic4"]))
print("periodic4_perp keeps this fraction of the centroids' RMS in the unprojected planes:",
      {L: round(perp_retained[L], 3) for L in LAYERS[::5]}, flush=True)
if args.subspaces:                 # the planes and the centering point of another fit replace the ones above
    fit = np.load(args.subspaces)
    for L in LAYERS:
        hex_mean[L] = fit[f"mean_L{L}"].astype(np.float64)
        for name, key in [("periodic4_perp", "both_perp"), ("period8_perp", "period8_perp"), ("period4_perp", "period4_perp")]:
            bases[name][L] = fit[f"{key}_L{L}"].astype(np.float64)
    perp_retained = {}             # refers to the planes fitted here, not to these
    print(f"planes and centering point taken from {args.subspaces}", flush=True)

# ── Documents (per document, per line: first the width, then the characters) ──
def make_documents(seed, n_docs, widths):
    doc_rng = random.Random(seed)
    documents = []
    for _ in range(n_docs):
        line_widths, lines = [], []
        for _ in range(args.n_lines):
            width = doc_rng.choice(widths)
            line_widths.append(width)
            lines.append("".join(doc_rng.choice(CHARACTERS) for _ in range(width)) + "\n")
        documents.append({"text": "".join(lines), "line_widths": line_widths})
    return documents


documents = make_documents(args.seed, args.n_docs, WIDTHS)

# ── Model ──
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": args.device}, dtype=torch.bfloat16)
model.eval()
newline_token_ids = sorted(tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid]))
newline_set = set(newline_token_ids)

# ── Tokens: every non-newline token is recorded with its line and its character count ──
rec = {"doc": [], "line": [], "count": [], "width": [], "newline_next": [], "next_token_length": []}
tokenized = []                     # per document: token ids, recorded positions, recorded positions on line 3 onward
for d, document in enumerate(documents):
    token_ids = tokenizer.encode(document["text"], add_special_tokens=True)
    assert token_ids[0] == tokenizer.bos_token_id
    texts = [tokenizer.decode([tid]) for tid in token_ids[1:]]
    assert "".join(texts) == document["text"], f"document {d}: tokens do not spell out the document"

    # character count on the line after each token; a newline must be its own token and must come
    # exactly at the line's recorded width
    positions, from_line3, line, count = [], [], 1, 0
    for i, s in enumerate(texts, start=1):
        if "\n" in s:
            assert s == "\n" and count == document["line_widths"][line - 1]
            line, count = line + 1, 0
        else:
            count += len(s)
            positions.append(i)
            if line >= 3:
                from_line3.append(i)
            rec["doc"].append(d)
            rec["line"].append(line)
            rec["count"].append(count)
            rec["width"].append(document["line_widths"][line - 1])
            rec["newline_next"].append(token_ids[i + 1] in newline_set)
            rec["next_token_length"].append(len(tokenizer.decode([token_ids[i + 1]])))
    tokenized.append((token_ids, positions, from_line3))

mean_t = {L: torch.tensor(hex_mean[L], dtype=torch.float32, device=args.device) for L in LAYERS}
active = {"name": None}            # condition ablated in the current forward pass (None: nothing; "collect": phase 1)
collected = {}


def make_hook(L):
    def hook(module, inputs, output):
        if active["name"] is None:
            return None
        h = output[0] if isinstance(output, tuple) else output
        if active["name"] == "collect":
            collected[L] = h.detach()
            return None
        hf = h.float()
        V = basis_t[active["name"]][L]
        h_abl = (hf - ((hf - mean_t[L]) @ V.T) @ V).to(h.dtype)
        return (h_abl,) + tuple(output[1:]) if isinstance(output, tuple) else h_abl
    return hook


for L in LAYERS:                   # output of block L, the same point as the centroids' layer L
    model.model.layers[L].register_forward_hook(make_hook(L))

# ── Token-PC controls (--pc-pools). Phase 1: a clean pass over the test documents (or the --pc-docs documents) that
# accumulates, per layer, the second-moment matrix of the token activations around the hex centroid mean (non-newline
# tokens from line 3 on; float32 on the GPU) ──
POOLS = [(n, s) for n in args.pc_pools for s in range(args.pc_draws)]
PC_NAME = "rawpc4" if args.pc_center == "token-mean" else "tokpc4"
TOKPC = [f"{PC_NAME}_top{n}_s{s}" for n, s in POOLS]
stats = {}
if TOKPC:
    C = {L: torch.zeros((d_model, d_model), dtype=torch.float32, device=args.device) for L in LAYERS}
    sums = {L: torch.zeros(d_model, dtype=torch.float64, device=args.device) for L in LAYERS}
    n_tokens = 0
    active["name"] = "collect"
    pc_tokenized = tokenized
    if args.pc_docs:               # other documents: tokenized and checked as the test documents are
        assert args.pc_docs_seed != args.seed, "the --pc-docs documents would include the test documents"
        pc_tokenized = []
        for d, document in enumerate(make_documents(args.pc_docs_seed, args.pc_docs, [8 * m for m in range(2, 9)])):
            token_ids = tokenizer.encode(document["text"], add_special_tokens=True)
            texts = [tokenizer.decode([tid]) for tid in token_ids[1:]]
            assert "".join(texts) == document["text"], f"PC document {d}: tokens do not spell out the document"
            from_line3, line, count = [], 1, 0
            for i, s in enumerate(texts, start=1):
                if "\n" in s:
                    assert s == "\n" and count == document["line_widths"][line - 1]
                    line, count = line + 1, 0
                else:
                    count += len(s)
                    if line >= 3:
                        from_line3.append(i)
            pc_tokenized.append((token_ids, None, from_line3))
        print(f"token PCs from {len(pc_tokenized)} other documents (seed {args.pc_docs_seed})", flush=True)
    for token_ids, _, from_line3 in tqdm(pc_tokenized, desc="token second moments"):
        model(torch.tensor([token_ids], device=args.device))
        idx = torch.tensor(from_line3, device=args.device)
        n_tokens += len(from_line3)
        for L in LAYERS:
            hc = collected[L][0, idx].float() - mean_t[L]
            C[L] += hc.T @ hc
            sums[L] += hc.double().sum(0)
    active["name"] = None
    collected.clear()
    generators = {name: np.random.default_rng([args.pc_seed, n, s]) for name, (n, s) in zip(TOKPC, POOLS)}
    for name in TOKPC:
        bases[name] = {}
    # offset: the tokens' mean minus the hex centroid mean (lowercase test documents against centroids that pool
    # lowercase and uppercase documents); its share of the second moment, and how much of it each subspace contains
    stats = {name: {"activation_share": [], "offset_in_subspace": []} for name in CONDITIONS + TOKPC}
    stats["_offset"] = {"offset_share_of_second_moment": []}
    stats["_top_pcs"] = {f"top{n}_share_of_variance": [] for n in sorted(set(args.pc_pools))}
    for name in TOKPC:
        stats[name].update({"survived": [], "centroid_var_removed": [], "in_planes": []})
    for L in LAYERS:
        CL = C[L].double()
        offset = sums[L] / n_tokens
        M = CL - n_tokens * torch.outer(offset, offset) if args.pc_center == "token-mean" else CL
        evals, evecs = torch.linalg.eigh(M)
        top_pcs = evecs.flip(1)[:, :max(args.pc_pools)].T.cpu().numpy()                      # (largest N, d), descending
        evals = evals.flip(0).cpu().numpy()
        for n in sorted(set(args.pc_pools)):          # share of the matrix's trace held by its top N eigenvectors
            stats["_top_pcs"][f"top{n}_share_of_variance"].append(float(evals[:n].sum() / evals.sum()))
        CL, offset = CL.cpu().numpy(), offset.cpu().numpy()
        stats["_offset"]["offset_share_of_second_moment"].append(float(n_tokens * offset @ offset / np.trace(CL)))
        planes4 = bases["periodic4_perp"][L]
        keep = np.linalg.qr(np.vstack([prose_pcs_by_layer[L], planes4]).T)[0].T          # prose PCs and both planes, 14d
        Xc = hex_centroids[L] - hex_centroids[L].mean(axis=0, keepdims=True)
        for name, (n, s) in zip(TOKPC, POOLS):
            V = np.linalg.qr((generators[name].standard_normal((4, n)) @ top_pcs[:n]).T)[0].T
            left = V - (V @ keep.T) @ keep
            bases[name][L] = np.linalg.qr(left.T)[0].T
            W = bases[name][L]
            stats[name]["survived"].append(float((left ** 2).sum() / 4))
            stats[name]["centroid_var_removed"].append(float((np.linalg.norm(Xc @ W.T) ** 2) / (Xc ** 2).sum()))
            stats[name]["in_planes"].append(float((np.linalg.norm(W @ planes4.T) ** 2) / 4))
            assert np.abs(W @ keep.T).max() < 1e-8, (L, name)
        for name in CONDITIONS + TOKPC:
            W = bases[name][L]
            stats[name]["activation_share"].append(float(np.trace(W @ CL @ W.T) / np.trace(CL)))
            stats[name]["offset_in_subspace"].append(float(np.linalg.norm(W @ offset) ** 2 / (offset @ offset)))
    del C
    for key, values in stats["_top_pcs"].items():
        print(f"{key.split('_')[0]} PCs hold {np.mean(values):.1%} of the "
              f"{'covariance' if args.pc_center == 'token-mean' else 'second moment'} (layers {LAYERS[0]}-{LAYERS[-1]}: "
              f"{min(values):.1%} to {max(values):.1%})")
    print(f"\nthe offset (token mean minus hex centroid mean) holds {np.mean(stats['_offset']['offset_share_of_second_moment']):.1%} "
          f"of the second moment around the hex centroid mean (mean over layers)")
    print(f"\n{'condition':>20} {'activation share':>17} {'offset in it':>13} {'survived':>9} {'centroid var':>13}   "
          f"(means over layers {LAYERS[0]}-{LAYERS[-1]})")
    for name in CONDITIONS + TOKPC:
        st = stats[name]
        extra = (f" {np.mean(st['survived']):9.1%} {np.mean(st['centroid_var_removed']):13.2%}" if name in TOKPC else "")
        print(f"{name:>20} {np.mean(st['activation_share']):17.3%} {np.mean(st['offset_in_subspace']):13.2%}{extra}", flush=True)
    if args.stats_only:
        raise SystemExit(0)
CONDITIONS = CONDITIONS + TOKPC
basis_t = {name: {L: torch.tensor(bases[name][L], dtype=torch.float32, device=args.device) for L in LAYERS}
           for name in CONDITIONS}

# ── Run ──
RUNS = ["clean"] + CONDITIONS
p_runs = {name: [] for name in RUNS}
logp_runs = {name: [] for name in RUNS}      # log-probability of the token that actually comes next
for token_ids, positions, _ in tqdm(tokenized):
    ids = torch.tensor([token_ids], device=args.device)
    pos = torch.tensor(positions, device=args.device)
    next_ids = torch.tensor([token_ids[i + 1] for i in positions], device=args.device)
    for name in RUNS:
        active["name"] = None if name == "clean" else name
        logits = model(ids).logits[0, pos].float()
        p_runs[name].append(logits.softmax(dim=-1)[:, newline_token_ids].sum(-1).cpu().numpy())
        logp_runs[name].append(logits.log_softmax(dim=-1).gather(1, next_ids[:, None])[:, 0].cpu().numpy())
    active["name"] = None

rec = {k: np.array(v) for k, v in rec.items()}
P = {name: np.concatenate(p_runs[name]) for name in RUNS}
LP = {name: np.concatenate(logp_runs[name]) for name in RUNS}
np.savez(out_dir / f"results{suffix}.npz", **rec, **{f"p_{name}": P[name] for name in RUNS},
         **{f"logp_{name}": LP[name] for name in RUNS},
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
# losses on the tokens of lines 3 onward: -log p of the newline where one came (nats per newline), and of the hex
# token that came next, per character (nats per character)
nl, hx = use & rec["newline_next"], use & ~rec["newline_next"]
newline_loss = {name: float(-LP[name][nl].mean()) for name in RUNS}
hex_loss = {name: float(-LP[name][hx].sum() / rec["next_token_length"][hx].sum()) for name in RUNS}
json.dump({"seed": args.seed, "n_docs": args.n_docs, "n_lines": args.n_lines, "factor": args.factor, "widths": WIDTHS,
           "ablation_layers": [LAYERS[0], LAYERS[-1]], "counts": counts, "mean_by_count": mean_by_count,
           "other_counts_mean": other_mean, "logodds_jump": jump, "newline_came": newline_came,
           "perp_retained_rms": perp_retained, "newline_loss": newline_loss, "hex_loss_per_character": hex_loss,
           "subspaces": args.subspaces, "pc_docs": args.pc_docs, "pc_docs_seed": args.pc_docs_seed if args.pc_docs else None,
           **({"tokpc": {"pools": args.pc_pools, "draws": args.pc_draws, "seed": args.pc_seed, "center": args.pc_center,
                         "means_over_layers": {name: {k: float(np.mean(v)) for k, v in st.items()} for name, st in stats.items()},
                         "activation_share_by_layer": {name: st["activation_share"] for name, st in stats.items()
                                                       if not name.startswith("_")}}}
              if TOKPC else {})}, open(out_dir / f"summary{suffix}.json", "w"), indent=1)

print(f"\nP(newline next) at the counts where a line can end, lines 3+, ablated at layers {LAYERS[0]}-{LAYERS[-1]}")
print(f"{'':>16}" + "".join(f"{w:>8}" for w in WIDTHS) + f"{'other':>8}")
print(f"{'newline came':>16}" + "".join(f"{v:>8.3f}" for v in newline_came))
for name in RUNS:
    print(f"{name:>16}" + "".join(f"{mean_by_count[name][w - 1]:>8.3f}" for w in WIDTHS) + f"{other_mean[name]:>8.4f}")
print("\nlog-odds jump from the count before each line end to the line end")
for name in RUNS:
    print(f"{name:>16}" + "".join(f"{v:>8.2f}" for v in jump[name]))
print("\nloss change from nothing ablated: newline (nats per newline), hex (nats per character)")
for name in RUNS:
    print(f"{name:>20} {newline_loss[name] - newline_loss['clean']:+8.3f} {hex_loss[name] - hex_loss['clean']:+9.4f}")
