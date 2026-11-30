# Finds the latents of one Gemma Scope SAE that tile the character count manifold of
# gemma-2-9b, and writes the tiling figure for that SAE.
#
# What it does:
#   1. Harvest. Project Gutenberg paragraphs are wrapped with textwrap to every line width in
#      [--width-min, --width-max) (--docs-per-width documents per width, 10-50 lines each).
#      Each document is run through gemma-2-9b; the residual stream after block --layer is
#      encoded with the SAE. Walking the tokens from the third newline token on, every
#      non-newline token is assigned the character count of its line up to and including that
#      token. For each count in [--min-count, --max-count] the script accumulates the number
#      of tokens, the sum of residual vectors, the number of tokens on which each latent is
#      active (activation > 0), and the sum of each latent's activations.
#   2. Selection. A latent is kept if it is in all three of: the top --k-freq latents by
#      firing frequency over the counted tokens; the top --k-pc latents by the norm of the
#      unit-normalised decoder direction projected onto the top 6 principal components of the
#      per-count mean residual vectors (centroids); the top --k-nmi latents by I(C; F) / H(F),
#      the mutual information between character count C and binary firing F divided by the
#      entropy of F. The kept latents are ordered by preferred character count.
#   3. Figure data. Tuning curves p(latent fires | count), centroids in PCs 1-3, decoder
#      directions and decoder bias in the same PCs, and the centroids of the SAE
#      reconstruction that keeps only the selected latents.
#
# Blog figures:
#   figures/char-count-tiling-gemma-2-9b-width_16k_l0_118_c10to150w160.html   (no arguments)
#   figures/char-count-tiling-gemma-2-9b-width_16k_l0_118_c1to300.html
#       (--min-count 1 --max-count 300 --width-max 330 --docs-per-width 10 --tag c1to300)
# The runs for the other SAEs (16k at L0 10, 60, 255; 131k at L0 9, 49, 162) feed
# fig_l0_width_grid.py and fig_across_sparsity.py; README.md lists the command for each.
#
# Inputs:
#   google/gemma-2-9b, the Gemma Scope SAE release gemma-scope-9b-pt-res (via sae_lens) and
#   the dataset agentlans/project-gutenberg-top100, all from the Hugging Face hub.
#   ../prose_character_count/data/gemma-2-9b-double-c10to150-w160.json (or
#   gemma-2-9b-double-c1to300.json when the count range is 1-300), written by
#   prose_character_count/centroids_by_layer.py. It is used only to choose the sign of each
#   principal component so that the orientation matches the centroids-by-layer figure. If the
#   file is absent the signs are left as PCA returns them.
#
# Outputs, with <run> = width_<sae width>_l0_<L0>_<tag> (prefixed layer<L>_ unless layer 11):
#   data/<run>/harvest.npz             per-count sums from step 1 (reused by --skip-harvest)
#   data/<run>/gemma-2-9b-tiling.json  figure data (also read by the fig_* scripts and
#                                      harvest_width_tuning.py in this directory)
#   figures/char-count-tiling-gemma-2-9b-<run>.html   self-contained figure
#
# Usage (from the repo root):
#   uv run sae_tiling/tiling.py                  # needs a GPU; about 2 minutes of forward
#                                                # passes for the default 2,800 documents,
#                                                # plus model loading
#   uv run sae_tiling/tiling.py --skip-harvest   # reuse data/<run>/harvest.npz: no model
#                                                # forward passes, only the SAE weights are
#                                                # loaded (works with --device cpu)
# --skip-harvest redoes the selection and the outputs from the cached sums, so the three K
# thresholds can be changed without a new harvest. Changing the SAE, the count range or the
# widths requires a new harvest.

import argparse
import json
import random
import textwrap
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from sklearn.decomposition import PCA

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--layer", type=int, default=11, help="gemma-scope-9b-pt-res layer (resid_post)")
p.add_argument("--sae-width", default="16k", help="gemma-scope SAE width, e.g. 16k, 131k")
p.add_argument("--l0", type=int, default=118, help="gemma-scope SAE average L0")
# The defaults are the settings of the main tiling figure: counts 10-150 on documents of
# widths 20-159. Counts 1-9 are excluded there because they are reached only by short first
# tokens and their centroids lie far from the rest, which changes the PCA basis.
p.add_argument("--k-freq", type=int, default=8000, help="top-K latents by firing frequency")
p.add_argument("--k-pc", type=int, default=500, help="top-K latents by PC1-6 decoder projection")
p.add_argument("--k-nmi", type=int, default=1000, help="top-K latents by NMI with character count")
p.add_argument("--min-count", type=int, default=10, help="min character count for centroids")
p.add_argument("--max-count", type=int, default=150, help="max character count for centroids")
p.add_argument("--width-min", type=int, default=20, help="min document line width")
p.add_argument("--width-max", type=int, default=160, help="max document line width (exclusive)")
p.add_argument("--width-step", type=int, default=1, help="step between document line widths")
p.add_argument("--docs-per-width", type=int, default=20, help="documents wrapped per width")
p.add_argument("--tag", default="c10to150w160", help="suffix on the run directory name, to keep variant runs separate")
p.add_argument("--skip-harvest", action="store_true")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
DEVICE = args.device
HF_NAME = "google/gemma-2-9b"
LAYER = args.layer
SAE_RELEASE = "gemma-scope-9b-pt-res"
SAE_ID = f"layer_{LAYER}/width_{args.sae_width}/average_l0_{args.l0}"
WIDTHS = list(range(args.width_min, args.width_max, args.width_step))
DOCS_PER_WIDTH = args.docs_per_width
MIN_LINES_PER_DOC = 10
MAX_LINES_PER_DOC = 50
MIN_COUNT, MAX_COUNT = args.min_count, args.max_count

torch.set_grad_enabled(False)
random.seed(0)
np.random.seed(0)

# One data subdirectory per (layer, SAE width, L0, tag); layer 11 has no layer prefix.
layer_prefix = "" if args.layer == 11 else f"layer{args.layer}_"
out_dir = HERE / "data" / (layer_prefix + f"width_{args.sae_width}_l0_{args.l0}" + (f"_{args.tag}" if args.tag else ""))
out_dir.mkdir(parents=True, exist_ok=True)
stem = HF_NAME.split("/")[-1]
cache_path = out_dir / "harvest.npz"

# The SAE is needed in both paths (decoder directions + PC1-6 projection scores),
# but only the harvest path runs the big LM, so the SAE alone can load on CPU.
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
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from nnsight import LanguageModel
    from tqdm import tqdm

    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
    hf_model.eval()
    model = LanguageModel(hf_model, tokenizer=tokenizer)

    newline_token_ids = {tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}

    # Load Project Gutenberg paragraphs, keeping those longer than 50 words
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)

    # precompute cheap per-paragraph stats so the width loop can skip non-candidates
    max_word_lens = [max(len(w) for w in p.split()) for p in paragraphs]
    para_lens = [len(p) for p in paragraphs]

    # Wrap paragraphs to mixed line widths (so character count decorrelates from line
    # position); reshuffle scan order per width so different widths draw different
    # paragraphs. Docs must wrap to >= MIN_LINES_PER_DOC lines, truncated at MAX.
    documents = []
    order = list(range(len(paragraphs)))
    for width in tqdm(WIDTHS, desc="Wrapping paragraphs"):
        random.shuffle(order)
        n = 0
        for i in order:
            if max_word_lens[i] > width or para_lens[i] < MIN_LINES_PER_DOC * width // 2:
                continue
            lines = textwrap.wrap(paragraphs[i], width=width)
            if len(lines) >= MIN_LINES_PER_DOC:
                documents.append("\n".join(lines[:MAX_LINES_PER_DOC]) + "\n")
                n += 1
                if n >= DOCS_PER_WIDTH:
                    break
        if n < DOCS_PER_WIDTH:
            print(f"width {width}: only {n}/{DOCS_PER_WIDTH} docs")
    print(f"{len(documents)} documents")

    # Accumulate, grouped by character count since line start: residual-stream sums
    # (for the spiral) and per-latent firing counts (for tuning curves / NMI).
    resid_sums_t = torch.zeros((MAX_COUNT + 1, d_model), dtype=torch.float64, device=DEVICE)
    fire_sums_t = torch.zeros((MAX_COUNT + 1, d_sae), dtype=torch.float64, device=DEVICE)
    latent_sums_t = torch.zeros((MAX_COUNT + 1, d_sae), dtype=torch.float64, device=DEVICE)
    counts = np.zeros(MAX_COUNT + 1, dtype=np.int64)
    decode_cache = {}

    for doc in tqdm(documents):
        token_ids = tokenizer.encode(doc, add_special_tokens=True)
        with model.trace(torch.tensor([token_ids], device=DEVICE)):
            acts = model.model.layers[LAYER].output[0].detach().save()
        acts = acts.reshape(-1, d_model)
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
# firing F, over the empirical p(c) (no constant-width correction needed).
joint = np.stack([n_c - fires, fires], axis=2) / n_c.sum()   # (C, d_sae, 2) p(c, f)
p_c = joint.sum(axis=2)[:, :, None]
p_f = joint.sum(axis=0)[None, :, :]
mi = np.where(joint > 0, joint * np.log2(joint / (p_c * p_f + 1e-30) + 1e-30), 0).sum(axis=(0, 2))
h_f = -np.where(p_f > 0, p_f * np.log2(p_f + 1e-30), 0).sum(axis=2)[0]
nmi = mi / np.maximum(h_f, 1e-10)

# The character count spiral: PCA on the mean residual stream per character count.
mean_resid = resid_sums[char_counts] / counts[char_counts, None]
pca = PCA(n_components=6).fit(mean_resid)
proj = pca.transform(mean_resid)                        # (C, 6)

# Match the displayed PC orientations to the centroids-by-layer figure of
# prose_character_count: flip each PC to positively correlate with that figure's
# projections at this layer over the shared character counts. PCA signs are arbitrary,
# so this changes orientation only; components_ is flipped along with proj so the
# decoder directions, b_dec, and reconstruction projections all stay consistent.
# Runs with counts 1-300 align to the 1-300 reference; everything else to the
# counts 10-150 one.
ref_name = f"{stem}-double-c1to300.json" if (MIN_COUNT, MAX_COUNT) == (1, 300) else f"{stem}-double-c10to150-w160.json"
slider_ref = HERE.parent / "prose_character_count" / "data" / ref_name
if HF_NAME == "google/gemma-2-9b" and slider_ref.exists():
    sl = json.loads(slider_ref.read_text())
    sl_proj = dict(zip(sl["counts"], sl["layers"][LAYER]["proj"]))
    shared = [i for i, c in enumerate(char_counts) if c in sl_proj]
    ref = np.array([sl_proj[char_counts[i]] for i in shared])          # (S, 6)
    flip = np.where((proj[shared] * ref).sum(axis=0) < 0, -1.0, 1.0)
    proj *= flip
    pca.components_ *= flip[:, None]
    print(f"aligned PC signs to slider layer {LAYER}: flips {flip.astype(int).tolist()}")

# Fraction of each unit decoder direction lying in the PC1-6 spiral subspace.
W = sae.W_dec.detach().cpu().float().numpy()            # (d_sae, d_model)
W_unit = W / np.linalg.norm(W, axis=1, keepdims=True)
pc_projection = np.linalg.norm(W_unit @ pca.components_.T, axis=1)   # (d_sae,) in [0, 1]

# Three-K conjunction, then sort survivors by NMI (descending).
top_freq = set(latent_frequency.argsort()[::-1][:args.k_freq])
top_pc = set(pc_projection.argsort()[::-1][:args.k_pc])
top_nmi = set(nmi.argsort()[::-1][:args.k_nmi])
indices = sorted(top_freq & top_pc & top_nmi, key=lambda l: nmi[l], reverse=True)
print(f"top-{args.k_freq} freq ∩ top-{args.k_pc} PC1-6proj ∩ top-{args.k_nmi} NMI = {len(indices)} latents")

# Re-order selected latents by preferred (firing-probability-weighted) character
# count so the rainbow color scale runs monotonically along the spiral.
p_sel = p_active[:, indices]
p_norm = p_sel / np.maximum(p_sel.sum(axis=0, keepdims=True), 1e-12)
preferred = (np.array(char_counts)[:, None] * p_norm).sum(axis=0)
indices = [indices[i] for i in np.argsort(preferred)]
for l in indices:
    print(f"latent {l:5d}  NMI={nmi[l]:.4f}  freq={latent_frequency[l]:.4f}  PC1-6proj={pc_projection[l]:.4f}")

# Colors: HSV rainbow by rank in preferred-count order (reused on both panes).
hsv = colormaps["hsv"]
colors = [[int(255 * v) for v in hsv(0.9 * i / max(len(indices) - 1, 1))[:3]] for i in range(len(indices))]

# Decoder directions and bias projected into the spiral's PC1-3 subspace.
b_dec_pca = pca.transform(sae.b_dec.detach().cpu().float().numpy()[None, :])[0, :3]
decoder_dirs = [W[l] @ pca.components_[:3].T for l in indices]

# Reconstruction centroids: ablate every latent outside the selected set, then decode.
# gemma-scope SAEs use normalize_activations="none", so decode is affine
# (f @ W_dec + b_dec); decoding the masked *mean* latent activation per character count
# therefore equals averaging the per-token encode -> ablate -> decode reconstructions.
# Projected with the same PCA (axes from the raw centroids) for a direct comparison.
latent_mean = latent_sums[char_counts] / counts[char_counts, None]   # (C, d_sae)
f_masked = np.zeros_like(latent_mean)
f_masked[:, indices] = latent_mean[:, indices]
recon = sae.decode(torch.tensor(f_masked, dtype=torch.float32, device=DEVICE)).detach().cpu().numpy()
proj_recon = pca.transform(recon)[:, :3]

data = {
    "model": HF_NAME, "layer": LAYER, "sae": SAE_ID, "selection": "conjunction",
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

# ---- self-contained figure: the widget source (which imports Three.js from a CDN inside
# the module) and the data are both written inline into one HTML file, so the figure can be
# embedded where fetch() is not available. `export` declarations are legal in an inline
# module script, so the widget source is spliced in unmodified and mount() is called right
# below it with the data as a literal. body/figure margins are zeroed so an embed has no
# dead space below the figure.
panel_js = (HERE / "widgets" / "char-tiling-panel.js").read_text()
figure_name = f"char-count-tiling-{stem}-{out_dir.name}.html"
data_json = json.dumps(data, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in data_json
FIGURE_HTML = f"""<!doctype html><meta charset="utf-8">
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
"""
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / figure_name).write_text(FIGURE_HTML)
print(f"Wrote {out_dir / (stem + '-tiling.json')} and {HERE / 'figures' / figure_name}")
