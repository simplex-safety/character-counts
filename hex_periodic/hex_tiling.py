# Character-count statistics of every Gemma Scope SAE latent on exact-width hex documents
# (gemma-2-9b, layer 11, 16k SAE, average L0 118), and the latents that tile the count.
#
# Not a blog figure by itself. Its outputs are inputs to the hex periodic community:
#   find_community.py     scores every latent for periodicity from harvest.npz and reports
#                         overlap with the latent ids selected here (gemma-2-9b-tiling.json)
#   harvest_top_docs.py   reads the hex tuning curves from harvest.npz
#
# Corpus: lines of random hex digits with a newline exactly every W characters, widths 20-80,
# 20 documents per width x 30 lines, each document all-lowercase or all-uppercase at random,
# random.Random(0) (the same generator as harvest_hex_pca.py, so the same 1,220 documents).
# Each document is tokenized without special tokens, cut at 2,048 tokens, and BOS is
# prepended. The walk starts at the third newline token (so tokens are on line 4 onward);
# the character count of a token is the number of characters in its line up to and
# including the token; tokens containing a newline are not counted. Counts 10-80.
#
# Harvest: residual stream after block 11 (forward hook; the upper blocks are dropped), SAE
# encoded in float32. Per count: number of positions, residual sums, per-latent firing counts
# (activation > 0) and activation sums.
#
# Selection (same criteria as sae_tiling/tiling.py, plus an amplitude floor): latents in the
# top --k-freq by firing frequency, the top --k-pc by the norm of the unit decoder direction
# projected onto PCs 1-6 of the count centroids, the top --k-nmi by normalized mutual
# information between count and firing, and with max over counts of p(fire | count) at least
# --min-peak-p. Survivors are ordered by preferred (firing-probability-weighted) count.
#
# Outputs, in data/hex_tiling/layer<L>_width_16k_l0_<X>/:
#   harvest.npz              per-count sums (reused by --skip-harvest)
#   gemma-2-9b-tiling.json   selected latents with tuning curves, centroid PCA projections,
#                            decoder directions and reconstruction centroids in PC1-3
#
# Usage (from the repo root):
#   uv run hex_periodic/hex_tiling.py --device cuda:0
#   uv run hex_periodic/hex_tiling.py --skip-harvest
# Needs one GPU for the harvest (1,220 documents through 12 blocks: a few minutes).
# --skip-harvest recomputes the JSON from harvest.npz and needs only the SAE weights.

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from sklearn.decomposition import PCA

# gemma-scope 16k average_l0 option closest to 118, per layer
L0_PICKS = {11: 118, 12: 130, 13: 132, 14: 137}

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--layer", type=int, default=11, choices=sorted(L0_PICKS))
p.add_argument("--l0", type=int, default=None, help="override the per-layer L0 pick")
p.add_argument("--k-freq", type=int, default=8000, help="top-K latents by firing frequency")
p.add_argument("--k-pc", type=int, default=500, help="top-K latents by PC1-6 projection")
p.add_argument("--k-nmi", type=int, default=1000, help="top-K latents by NMI with char count")
# On hex, the bare three-K conjunction admits ~90-110 latents per layer, a quarter of
# which barely fire (peak p(fire|c) < 0.05, bimodal with a valley at 0.05-0.2): an
# absolute amplitude floor filters them without touching the strong population.
p.add_argument("--min-peak-p", type=float, default=0.2,
               help="require max over counts of p(fire|c) >= this")
p.add_argument("--min-count", type=int, default=10)
p.add_argument("--max-count", type=int, default=80)
p.add_argument("--width-min", type=int, default=20)
p.add_argument("--width-max", type=int, default=81, help="exclusive; exact-width cap is 80")
p.add_argument("--seqs-per-width", type=int, default=20)
p.add_argument("--lines-per-seq", type=int, default=30)
p.add_argument("--seq-len", type=int, default=2048, help="token cap per document")
p.add_argument("--skip-harvest", action="store_true")
args = p.parse_args()

DEVICE = args.device
HF_NAME = "google/gemma-2-9b"
LAYER = args.layer
L0 = args.l0 if args.l0 is not None else L0_PICKS[LAYER]
SAE_RELEASE = "gemma-scope-9b-pt-res"
SAE_ID = f"layer_{LAYER}/width_16k/average_l0_{L0}"
WIDTHS = list(range(args.width_min, args.width_max))
MIN_COUNT, MAX_COUNT = args.min_count, args.max_count
CHARS = ("0123456789abcdef", "0123456789ABCDEF")

torch.set_grad_enabled(False)

HERE = Path(__file__).resolve().parent
out_dir = HERE / "data" / "hex_tiling" / f"layer{LAYER}_width_16k_l0_{L0}"
out_dir.mkdir(parents=True, exist_ok=True)
stem = HF_NAME.split("/")[-1]
cache_path = out_dir / "harvest.npz"

from sae_lens import SAE
sae = SAE.from_pretrained(SAE_RELEASE, SAE_ID, device=DEVICE)
sae.eval()
d_sae = sae.cfg.d_sae
d_model = sae.cfg.d_in
print(f"SAE {SAE_ID}: d_in={d_model}, d_sae={d_sae}")

if args.skip_harvest:
    cache = np.load(cache_path)
    fire_sums = cache["fire_sums"]      # (MAX_COUNT+1, d_sae) firing counts
    latent_sums = cache["latent_sums"]  # (MAX_COUNT+1, d_sae) latent activation sums
    resid_sums = cache["resid_sums"]    # (MAX_COUNT+1, d_model) residual-stream sums
    counts = cache["counts"]            # (MAX_COUNT+1,) token positions per count
    print(f"Loaded cached harvest from {cache_path}: {counts.sum()} token positions")
else:
    from tqdm import tqdm
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
    model.eval()
    # Only layers 0..LAYER are needed for a hook on LAYER: drop the upper blocks and
    # call model.model directly so no logits are computed.
    model.model.layers = torch.nn.ModuleList(model.model.layers[: LAYER + 1])
    torch.cuda.empty_cache()
    base = model.model

    captured = {}
    def hook_fn(module, inputs, output):
        captured["acts"] = (output[0] if isinstance(output, tuple) else output).detach()
    base.layers[LAYER].register_forward_hook(hook_fn)

    newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}

    # Exact-width hex documents: every line is exactly W random hex chars; each
    # sequence all-lower or all-uppercase at random (same generator as harvest_hex_pca.py).
    rng = random.Random(0)
    documents = []
    for width in WIDTHS:
        for _ in range(args.seqs_per_width):
            chars = rng.choice(CHARS)
            lines = ["".join(rng.choice(chars) for _ in range(width)) for _ in range(args.lines_per_seq)]
            documents.append("\n".join(lines) + "\n")
    print(f"{len(documents)} hex documents (widths {WIDTHS[0]}-{WIDTHS[-1]})")

    resid_sums_t = torch.zeros((MAX_COUNT + 1, d_model), dtype=torch.float64, device=DEVICE)
    fire_sums_t = torch.zeros((MAX_COUNT + 1, d_sae), dtype=torch.float64, device=DEVICE)
    latent_sums_t = torch.zeros((MAX_COUNT + 1, d_sae), dtype=torch.float64, device=DEVICE)
    counts = np.zeros(MAX_COUNT + 1, dtype=np.int64)
    decode_cache = {}

    for doc in tqdm(documents):
        token_ids = tokenizer.encode(doc, add_special_tokens=False)[: args.seq_len]
        token_ids = [tokenizer.bos_token_id] + token_ids
        base(input_ids=torch.tensor([token_ids], device=DEVICE))
        acts = captured["acts"].reshape(-1, d_model)
        latents = sae.encode(acts.float())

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
        resid_sums_t.index_add_(0, cnt_t, acts[pos_t].double())
        fire_sums_t.index_add_(0, cnt_t, (latents[pos_t] > 0).double())
        latent_sums_t.index_add_(0, cnt_t, latents[pos_t].double())
        np.add.at(counts, position_counts, 1)

    fire_sums = fire_sums_t.cpu().numpy().astype(np.float32)
    latent_sums = latent_sums_t.cpu().numpy().astype(np.float32)
    resid_sums = resid_sums_t.cpu().numpy().astype(np.float32)
    np.savez(cache_path, fire_sums=fire_sums, latent_sums=latent_sums, resid_sums=resid_sums,
             counts=counts, layer=LAYER, sae_id=SAE_ID,
             widths=np.array([args.width_min, args.width_max]),
             count_range=np.array([MIN_COUNT, MAX_COUNT]))
    print(f"{counts.sum()} token positions; cached harvest to {cache_path}")

# ---- per-count statistics over the observed character counts ----
char_counts = [c for c in range(MIN_COUNT, MAX_COUNT + 1) if counts[c] > 0]
fires = fire_sums[char_counts]                          # (C, d_sae) firing counts
n_c = counts[char_counts][:, None].astype(np.float64)   # (C, 1) positions per count
p_active = fires / n_c                                   # p(fires | c)
latent_frequency = fires.sum(axis=0) / counts.sum()     # corpus firing frequency

# Normalized mutual information I(C; F)/H(F) between character count C and binary
# firing F, over the empirical p(c).
joint = np.stack([n_c - fires, fires], axis=2) / n_c.sum()   # (C, d_sae, 2) p(c, f)
p_c = joint.sum(axis=2)[:, :, None]
p_f = joint.sum(axis=0)[None, :, :]
mi = np.where(joint > 0, joint * np.log2(joint / (p_c * p_f + 1e-30) + 1e-30), 0).sum(axis=(0, 2))
h_f = -np.where(p_f > 0, p_f * np.log2(p_f + 1e-30), 0).sum(axis=2)[0]
nmi = mi / np.maximum(h_f, 1e-10)

# The character count manifold: PCA on the mean residual stream per character count.
mean_resid = resid_sums[char_counts] / counts[char_counts, None]
pca = PCA(n_components=6).fit(mean_resid)
proj = pca.transform(mean_resid)                        # (C, 6)

# Fraction of each unit decoder direction lying in the PC1-6 count subspace.
W = sae.W_dec.detach().cpu().float().numpy()            # (d_sae, d_model)
W_unit = W / np.linalg.norm(W, axis=1, keepdims=True)
pc_projection = np.linalg.norm(W_unit @ pca.components_.T, axis=1)   # (d_sae,) in [0, 1]

# Three-K conjunction plus the amplitude floor, then sort survivors by NMI (descending).
top_freq = set(latent_frequency.argsort()[::-1][:args.k_freq])
top_pc = set(pc_projection.argsort()[::-1][:args.k_pc])
top_nmi = set(nmi.argsort()[::-1][:args.k_nmi])
strong = set(np.nonzero(p_active.max(axis=0) >= args.min_peak_p)[0])
indices = sorted(top_freq & top_pc & top_nmi & strong, key=lambda l: nmi[l], reverse=True)
print(f"top-{args.k_freq} freq ∩ top-{args.k_pc} PC1-6proj ∩ top-{args.k_nmi} NMI "
      f"∩ peak-p>={args.min_peak_p} = {len(indices)} latents")

# Re-order selected latents by preferred (firing-probability-weighted) count.
p_sel = p_active[:, indices]
p_norm = p_sel / np.maximum(p_sel.sum(axis=0, keepdims=True), 1e-12)
preferred = (np.array(char_counts)[:, None] * p_norm).sum(axis=0)
indices = [indices[i] for i in np.argsort(preferred)]
for l in indices:
    print(f"latent {l:5d}  NMI={nmi[l]:.4f}  freq={latent_frequency[l]:.4f}  PC1-6proj={pc_projection[l]:.4f}")

# Colors: HSV rainbow by rank in preferred-count order.
hsv = colormaps["hsv"]
colors = [[int(255 * v) for v in hsv(0.9 * i / max(len(indices) - 1, 1))[:3]] for i in range(len(indices))]

# Decoder directions and bias projected into the manifold's PC1-3 subspace.
b_dec_pca = pca.transform(sae.b_dec.detach().cpu().float().numpy()[None, :])[0, :3]
decoder_dirs = [W[l] @ pca.components_[:3].T for l in indices]

# Reconstruction centroids: ablate every latent outside the selected set, then decode
# (gemma-scope decode is affine, so decoding the masked mean latent activation equals
# averaging per-token encode -> ablate -> decode).
latent_mean = latent_sums[char_counts] / counts[char_counts, None]   # (C, d_sae)
f_masked = np.zeros_like(latent_mean)
f_masked[:, indices] = latent_mean[:, indices]
recon = sae.decode(torch.tensor(f_masked, dtype=torch.float32, device=DEVICE)).detach().cpu().numpy()
proj_recon = pca.transform(recon)[:, :3]

data = {
    "model": HF_NAME, "layer": LAYER, "sae": SAE_ID, "selection": "conjunction",
    "corpus": "exact-width hex",
    "char_counts": char_counts,
    "proj": [[round(v, 3) for v in row[:3]] for row in proj.tolist()],
    "proj_recon": [[round(float(v), 3) for v in row] for row in proj_recon.tolist()],
    "evr": [round(v, 4) for v in pca.explained_variance_ratio_[:3].tolist()],
    "b_dec": [round(float(v), 3) for v in b_dec_pca],
    "latents": [{
        "id": int(l),
        "color": colors[i],
        "p": [round(float(v), 4) for v in p_active[:, l]],
        "dir": [round(float(v), 4) for v in decoder_dirs[i]],
        "nmi": round(float(nmi[l]), 4),
        "freq": round(float(latent_frequency[l]), 5),
        "pc_proj": round(float(pc_projection[l]), 4),
        "preferred": round(float(preferred[np.argsort(preferred)][i]), 1),
    } for i, l in enumerate(indices)],
}
with open(out_dir / f"{stem}-tiling.json", "w") as f:
    json.dump(data, f, separators=(",", ":"))
print(f"Wrote {stem}-tiling.json in {out_dir}")
