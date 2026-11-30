# hex_periodic

Experiments on the periodic representation of character count on strings of hexadecimal digits.
The directory has three parts: (1) finding a Leiden community of Gemma Scope SAE latents that fire
periodically in character count, and showing their max-activating documents from The Pile;
(2) character-count centroids on a synthetic corpus of fixed-width hex lines, with PCA per layer;
(3) Fourier analysis of such centroids across counts, the period-8 and period-4 planes, and
comparisons across layers, models and corpora (hex, prose, digits, letters).

All commands are run from the repository root. `harvest_*.py` and `hex_tiling.py` need a GPU;
`find_community.py` and every `fig_*.py` run on CPU.

## Figures

| Blog figure (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs from outside this directory |
|---|---|---|---|---|
| `hex-periodic-community-maxact-docs-gemma-2-9b-layer11-l0118.html` | Six max-activating Pile documents, one per latent for six of the 14 latents of the periodic community; every token shaded by that latent's activation | `uv run hex_periodic/hex_tiling.py`<br>`uv run hex_periodic/find_community.py`<br>`uv run hex_periodic/harvest_top_docs.py`<br>`uv run hex_periodic/fig_maxact_docs.py --font <Commit Mono .woff2>` | `hex_tiling.py`: 1 GPU, a few minutes. `find_community.py`: CPU, 15 to 30 minutes, about 13 GB RAM. `harvest_top_docs.py`: 1 GPU and network, about 10 minutes. Figure: seconds | `sae_clustering/cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M/` (co-activation counts, firing counts, `top_docs.npz`, `metadata.json`); `sae_clustering/data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json` |
| `hex-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to80.html` | Hex character-count centroids (counts 10-80) in PCs 1-3 and 4-6, with a layer slider, Gemma-2-9B | `uv run hex_periodic/harvest_hex_pca.py gemma-2-9b`<br>`uv run hex_periodic/fig_centroids_by_layer.py gemma-2-9b` | 1 GPU, 1.5 minutes after model load. Figure: under a second | none |
| `hex-count-centroids-by-layer-qwen3-8b-pc1-6-c10to80.html` | The same for Qwen3-8B | `uv run hex_periodic/harvest_hex_pca.py qwen3-8b`<br>`uv run hex_periodic/fig_centroids_by_layer.py qwen3-8b` | 1 GPU, 1 minute after model load. Figure: under a second | none |
| `fourier-spectrum-hex-vs-prose-gemma-2-9b-layer12.html` | Normalized Fourier power against period (64/k, k = 1..32) at layer 12 of Gemma-2-9B, hex and prose | `uv run hex_periodic/harvest_fourier.py --model gemma-2-9b --corpus hex`<br>`uv run hex_periodic/harvest_fourier.py --model gemma-2-9b --corpus prose`<br>`uv run hex_periodic/fig_fourier_spectrum.py` | 1 GPU, 1-2.5 minutes per harvest. Figure: seconds | none |
| `hex-periodic-planes-gemma-2-9b-layer12.html` | Hex centroids at layer 12 of Gemma-2-9B projected onto the period-8 and period-4 planes | hex harvest for gemma-2-9b (above)<br>`uv run hex_periodic/fig_periodic_planes.py` | Figure: seconds | none |
| `hex-fourier-heatmap-and-plane-gemma-2-9b-gemma-4-31b-qwen3-8b.html` | For Gemma-2-9B, Gemma-4-31B and Qwen3-8B: Fourier power by layer and period on hex, and the centroids in a periodic plane at a selectable layer | `uv run hex_periodic/harvest_fourier.py --corpus hex --model M` for M = gemma-2-9b, gemma-4-31B, qwen3-8b<br>`uv run hex_periodic/fig_heatmap_and_plane.py` | 1 GPU per harvest: 1-2.5 minutes (8-9B models), 9 minutes (gemma-4-31B). Figure: about a minute | none |
| `periodic-planes-prose-overlap-gemma-2-9b.png` (+ `.pdf`) | Overlap of the two hex periodic planes with the prose character-count subspace, by layer, Gemma-2-9B | hex harvest for gemma-2-9b (above)<br>`uv run hex_periodic/fig_prose_overlap.py` | Figure: under a minute | `prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz` |
| `fourier-heatmaps-hex-vs-prose-gemma-2-9b-gemma-4-31b-qwen3-8b.png` (+ `.pdf`) | Fourier power by layer and period, hex (top row) and prose (bottom row), three models | `uv run hex_periodic/harvest_fourier_all.py --models gemma-2-9b gemma-4-31B qwen3-8b --corpora hex prose`<br>`uv run hex_periodic/fig_heatmaps_hex_vs_prose.py` | 1 GPU or more, 6 harvests. Figure: seconds | none |
| `hex-fourier-heatmaps-all-models.png` (+ `.pdf`) | Fourier power by layer and period on hex for 12 models | `uv run hex_periodic/harvest_fourier_all.py --corpora hex`<br>`uv run hex_periodic/fig_heatmaps_all_models.py` | 1 GPU or more, 12 harvests (under 1 minute for the smallest models, 7-9 minutes for gemma-2-27b and gemma-4-31B). Figure: seconds | none |
| `fourier-heatmaps-digits-hex-letters-gemma-2-9b.html` | Fourier power by layer and period for Gemma-2-9B on digits, hex, and letters tokenized one character per token | `uv run hex_periodic/harvest_fourier_all.py --models gemma-2-9b --corpora digits hex letters1t`<br>`uv run hex_periodic/fig_heatmaps_digits_hex_letters.py` | 1 GPU, 3 harvests of 1-2.5 minutes. Figure: seconds | none |

All Fourier harvests at once: `uv run hex_periodic/harvest_fourier_all.py --devices cuda:0 cuda:1 ...`
with no `--models` and no `--corpora` runs the 17 (model, corpus) pairs the figures read. It is
equivalent to these three invocations:

```
uv run hex_periodic/harvest_fourier_all.py --corpora hex                                            # 12 models
uv run hex_periodic/harvest_fourier_all.py --models gemma-2-9b gemma-4-31B qwen3-8b --corpora prose
uv run hex_periodic/harvest_fourier_all.py --models gemma-2-9b --corpora digits letters1t
```

The 12 models are gemma-2-2b, gemma-2-9b, gemma-2-27b, gemma-4-E2B, gemma-4-E4B, gemma-4-31B,
qwen3-4b, qwen3-8b, qwen3-14b, gpt2, pythia-410m and llama-3.1-8b (keys of `models.yaml`).
Pairs whose `data.npz` exists are skipped unless `--no-skip-completed` is given.

Numbers quoted in the text about the community:

| Statement | Command | Result file |
|---|---|---|
| The community has 14 latents at a Leiden resolution of 116 | `uv run hex_periodic/find_community.py` (resolution 116.6, seed 2; the run used by the figure) | `data/community/communities_res117.json`: top-ranked community, Leiden id 224, 14 latents |
| | `uv run hex_periodic/find_community.py --resolution 116.59144011798317 --out-tag _res116p59` (the resolution grid point of the Leiden sweep, 10^(62/30)) | `data/community/communities_res116p59.json`: Leiden id 226, the same 14 latents |
| At a resolution of 200 the community splits into 4 | `uv run hex_periodic/find_community.py --resolution 199.52623149688787 --out-tag ""` (grid point 10^(69/30), seed 2) | `data/community/communities.json`: the 14 latents fall into communities 526 (7 latents), 1539 (3), 1464 (2) and 1431 (2); the last two each also hold one latent outside the 14 |

Viewing notes: the two centroids-by-layer HTML files load Three.js from `https://esm.sh/three@0.160.0`
when opened, and the max-activating documents figure links the Source Sans 3 stylesheet from Google
Fonts; the other HTML figures load nothing external. The three PNG/PDF scripts ask
matplotlib for Times New Roman, then Nimbus Roman, then DejaVu Serif. The files in `figures/` were
rendered with Nimbus Roman; with that font installed the scripts reproduce the PNGs pixel for pixel,
and with another font the text and the crop change while the plotted data do not. The published
max-activating documents figure embeds the Commit Mono font: pass
`--font commit-mono-latin-400-normal.woff2` (from the npm package `@fontsource/commit-mono` 5.3.0)
to reproduce it byte for byte. Without `--font` the page is identical except for that one
`@font-face` rule and falls back to the system monospace font.

## Setup as implemented

### Models, layers, hook point

Models are loaded by Hugging Face name from `models.yaml` in bfloat16. Activations are the output
of every transformer block (the residual stream after the block). "Layer k" is the output of block
k, counted from 0; there is no embedding layer in the indexing. Gemma-2-9B has 42 layers,
Gemma-4-31B 60, Qwen3-8B 36. `harvest_hex_pca.py` reads the block outputs with PyTorch forward
hooks; `harvest_fourier.py` reads them with nnsight. BOS is prepended for Gemma and Llama models and
not for Qwen, GPT-2 and Pythia (`use_bos` in `models.yaml`).

### Two hex harvests

The hex figures come from two separate harvests with different widths and count ranges.

| | PCA by layer | Fourier and planes |
|---|---|---|
| Script | `harvest_hex_pca.py` | `harvest_fourier.py --corpus hex` |
| Figures | the two centroids-by-layer figures | Fourier spectrum, periodic planes, heatmap-and-plane, prose overlap, hex vs prose heatmaps, all-models heatmaps, digits/hex/letters heatmaps |
| Line widths W | 20, 21, ..., 80 | 20, 21, ..., 99 |
| Documents | 20 per width, 1,220 | 20 per width, 1,600 |
| Lines per document | 30 | 30 |
| Character counts | 10-80 (71 centroids) | 12-75 (64 centroids) |
| Analysis | `sklearn` PCA with 6 components per layer | FFT across counts; least-squares planes |

Both use the same generator: `random.Random(0)`; for each width in increasing order and each of the
20 documents, one call chooses the alphabet (`0-9a-f` or `0-9A-F`), then each of the 30 lines is W
characters drawn uniformly from that alphabet. Every line is exactly W characters and ends with a
newline. So each document is entirely lowercase or entirely uppercase, chosen at random per document,
and the first 1,220 documents of the Fourier corpus are the 1,220 documents of the PCA corpus. The
centroids of the two harvests still come from separate forward passes and different count ranges.
`hex_tiling.py` (SAE latents, below) uses the 20-80 corpus with counts 10-80.

### Tokens included and character count

The same rule is used by `harvest_hex_pca.py`, `harvest_fourier.py` and `hex_tiling.py`.

- A document is tokenized without special tokens and cut to its first 2,048 tokens; then BOS is
  prepended if the model uses one.
- A newline token is any vocabulary token whose decoded text contains `\n`. Documents with fewer
  than three newline tokens are skipped.
- The walk starts at the third newline token. The first three lines are therefore excluded and
  the tokens included are on line 4 onward.
- The character count of a token is the number of characters in its line up to and including the
  token's own characters. A token that contains a newline resets the count to the number of
  characters after its last newline and is not included. A token of several characters contributes
  only at the count of its last character.
- Tokens whose count lies in the range (10-80 or 12-75) are included. In the two centroid
  harvests, activations are summed per (layer, count) in float32 on the GPU and divided by the
  number of tokens in float64; the Fourier harvest then saves the centroids as float32.

### The 2,048-token cut

The cut applies to every corpus of both harvests and to `hex_tiling.py`. In `harvest_fourier.py` the
limit is the smaller of 2,048 and the model's `max_position_embeddings`, which gives 1,024 for GPT-2.
A document of width W has 30 (W + 1) characters, so wide documents lose their last lines:

- digits and letters1t on Gemma-2-9B have one token per character. Every document of width 68 or
  more is cut (640 of 1,600 documents); at width 99, 20 complete lines of the 30 reach the model.
  Count 12 has 39,920 tokens (43,200 without the cut) and count 75 has 10,000.
- hex on Gemma-2-9B: about 90% of tokens are a single character. Documents are cut from width 76 up
  (7 of 20 documents at width 76, 17 at width 77, all at width 78 and above). That is 464 of the 1,600
  documents of the 20-99 corpus and 84 of the 1,220 documents of the 20-80 corpus. In the Fourier
  harvest count 12 has 36,550 tokens and count 75 has 10,224. In the 20-80 corpus count 80 has
  the fewest tokens (501): only width-80 documents reach it, always as the last token before the
  newline.
- For the other models the affected widths depend on the tokenizer and were not measured.
- The prose documents have at most 50 lines of at most 99 characters (under 5,000 characters);
  whether any of them reaches 2,048 tokens was not measured.

### Other corpora of the Fourier harvest

All have widths 20-99, 20 documents per width, counts 12-75, and the token rule above.

- `digits`: as hex with the alphabet `0-9` (the per-document alphabet choice is still drawn, between
  two identical alphabets). On models that merge digits into multi-digit tokens some counts have no
  token and the script stops at its assertion that every count 12-75 is present.
- `letters1t`: as hex with the alphabet `a-z` or `A-Z` per document, and each character mapped to
  its single-token id instead of using the tokenizer on the whole document. The figure's panel
  subtitle says "random a-z"; half of the documents are uppercase.
- `prose`: dataset `agentlans/project-gutenberg-top100` (config `en`, split `train`, no pinned
  revision), paragraphs with more than 50 words, shuffled with `random.seed(0)`. For each width the
  paragraph order is reshuffled; a paragraph is skipped if it has a word longer than W or fewer than
  5 W characters; it is wrapped with `textwrap.wrap(width=W)` and kept if it has at least 10 lines,
  truncated to its first 50; the first 20 such paragraphs are used. Lines are at most W characters.

The Fourier spectrum and the hex vs prose heatmaps use this prose harvest (widths 20-99, counts
12-75). The prose overlap figure instead uses the prose centroids of `prose_character_count`
(widths 20-160, counts 10-150).

### PCA by layer (`harvest_hex_pca.py`, `fig_centroids_by_layer.py`)

Per layer, PCA with 6 components is fit to the 71 centroids (`sklearn.decomposition.PCA`, which
centers them). Each component's sign is flipped if its projections have a negative dot product
with the previous layer's projections. Projections are rounded to 2 decimals. The figure shows PCs
1-3 and 4-6 and joins the centroids in count order. The layer shown on load is 12 for Gemma-2-9B and
17 for Qwen3-8B.

### Fourier power (`harvest_fourier.py`)

For each layer, the 64 x d matrix of centroids for counts 12-75 is converted to float64, centered
across counts (the mean over counts is subtracted from every dimension), and divided by its
Frobenius norm. `numpy.fft.rfft` is applied along the count axis (bins k = 0..32, no 1/N factor),
and the power at bin k is the sum over dimensions of |F_k|^2 (`power_norm`). Bin k has period 64/k
characters, so periods 2, 4, 8, 16, 32 and 64 fall exactly on bins. With this normalization the
full 64-bin spectrum sums to 64 and the plotted bins k = 1..32 sum to about 32.
`fig_fourier_spectrum.py` recomputes the spectrum at layer 12 from the saved centroids and asserts
that it equals `power_norm`.

### Period-P planes

Used by `fig_periodic_planes.py`, `fig_heatmap_and_plane.py` and `fig_prose_overlap.py`, for P = 8
and P = 4, per layer:

1. Center the 64 hex centroids across counts.
2. Least-squares fit of the centered centroids on the two regressors cos(2 pi c / P) and
   sin(2 pi c / P), c = 12..75, without intercept (`numpy.linalg.lstsq`). This gives two
   coefficient vectors in the residual stream.
3. Orthonormalize the two vectors by QR. The first two scripts flip the signs so that R has a
   positive diagonal, which puts the first axis along the cos vector.
4. Project the centered centroids on the two axes. The plane's share of variance is the squared
   norm of the projection over the squared norm of the centered centroids.

Because the 64 counts cover whole periods, this plane is the span of the real and imaginary parts
of the DFT bin k = 64/P. At layer 12 of Gemma-2-9B the period-8 plane holds 35.4% of the centroid
variance and the period-4 plane 10.4%.

### Heatmap figures: periods, displayed layers, colour scales

All four heatmap figures show the bins with period between 2 and 16 (k = 4..32, 29 bins) in order
of increasing period, one row per layer.

- `fig_heatmap_and_plane.py` (three models, hex). Cell shown on load: Gemma-2-9B, period 8, layer
  12, set by hand (its period-8 power is largest at layer 18: 14.3 against 8.3 at layer 12);
  Gemma-4-31B, period 8, at the layer with the most period-8 power (32); Qwen3-8B, period 4, at
  the layer with the most period-4 power (17). Planes are computed for every layer; each layer's
  projection is divided by its largest absolute coordinate. Colour scale: one scale for the three
  heatmaps from 0 to the largest power at periods above 2.5 over the three models (14.305). Period 2
  is left out of that maximum, so period-2 cells above it saturate.
- `fig_heatmaps_hex_vs_prose.py` (three models, two corpora). One scale for the six panels from 0
  to the largest power at periods above 2.5 over the six panels (14.30); larger values saturate.
  Each prose panel is annotated with its own maximum over the plotted periods.
- `fig_heatmaps_all_models.py` (12 models, hex). One scale for the 12 panels from 0 to the largest
  power at periods above 2.5 over the 12 panels (14.30); the period-2 column saturates for
  Gemma-2-27B, Gemma-4-31B and Qwen3-14B. GPT-2 was run with 1,024-token documents.
- `fig_heatmaps_digits_hex_letters.py` (Gemma-2-9B, three corpora). One scale for the three panels
  from 0 to the largest power over all plotted cells, period 2 included (16.312, digits, period 8,
  layer 10). Nothing saturates.

### Prose overlap (`fig_prose_overlap.py`)

Per layer of Gemma-2-9B: V is the orthonormal basis of a period-P plane (steps 1-3 above, hex
centroids, counts 12-75, widths 20-99). The prose centroids are those of the synthetic prose corpus
of `prose_character_count` (widths 20-160, counts 10-150, 141 centroids; sums over both document
halves divided by counts). U is the top 10 right singular vectors of the centered prose centroids.
Panel (a) is ||V U^T||_F^2 / 2, the share of the plane inside the prose subspace; its baseline is
10/3584. Panel (b) is the share of the centered prose centroids' squared norm that lies in the
plane; its baseline is the mean over 20 random planes per layer (QR of a 3584 x 2 Gaussian matrix,
`numpy.random.default_rng(0)`). Layers 0-10 are shaded.

### The periodic community of SAE latents

- SAE: Gemma Scope `gemma-scope-9b-pt-res`, `layer_11/width_16k/average_l0_118`, on the output of
  block 11 of Gemma-2-9B. A latent fires where its activation is above 0.
- `hex_tiling.py`: the 20-80 hex corpus, counts 10-80, 1,189,845 token positions. The model runs
  in bfloat16 with the blocks above 11 removed; the SAE encodes float32 activations. Per count it
  stores the number of positions, residual sums, firing counts and activation sums for all 16,384
  latents. It also selects a hex tiling set: latents in the top 8,000 by firing frequency, the top
  500 by the norm of the unit decoder direction projected onto PCs 1-6 of the count centroids, the
  top 1,000 by normalized mutual information between count and firing, and with a peak
  p(fire | count) of at least 0.2. This gives 54 latents.
- `find_community.py`, graph: co-activation counts over 1,000,022,790 Pile tokens from
  `sae_clustering/cooccurrence` (the count matrix can be downloaded instead of harvested; see
  `sae_clustering/README.md`, "Data"). Latents with at least 100 firings are kept.
  C = 4 (p_ij - p_i p_j) with p_ii = p_i; 1e-4 times the mean of the diagonal is added to the
  diagonal; J = -inv(C); the edge weight is |J|. The 3,000,000 largest weights are kept (threshold
  0.61637).
- Partition: `leidenalg.find_partition` with `RBConfigurationVertexPartition`, edge weights,
  `n_iterations=-1`, resolution 116.6, seed 2 (leidenalg 0.12.0, igraph 1.0.0), giving 3,881
  communities. Resolution 116.6 is not a point of the sweep grid of `sae_clustering`; the grid
  point 116.59 gives the same 14 latents.
- Hex periodicity score of a latent: from p(fire | count) for counts 10-80 on hex, subtract the mean
  over counts, fit cos and sin at periods 8 and 4 by least squares, and take the fitted sum of
  squares over the total sum of squares. The score is set to 0 if the peak p(fire | count) is below
  0.1. A latent is called periodic if its score is at least 0.2 (30 latents).
- Communities with at least 3 members are ranked by the number of periodic members, then by mean
  score. The top one is the community of the figure: Leiden id 224, 14 latents (6369, 1032, 6776,
  9384, 11147, 5469, 8250, 12227, 15073, 4436, 6879, 1344, 5179, 6538), 5 of them periodic by the
  threshold, mean score 0.188, 13 of them in the hex tiling set. The script also reports each
  community's overlap with the prose character-count community (the best record of the Leiden
  sweep of `sae_clustering`).
- `harvest_top_docs.py`: for each of the 14 latents, the 50 documents with the most firing tokens
  recorded by the co-activation harvest (1,935,552 documents, first 1,024 tokens of each), 312
  distinct documents. They are fetched again by streaming `monology/pile-uncopyrighted` at revision
  `3be90335b66f24456a5d6659d9c8d208c0357119` with `dataset.shard(num_shards=4, index=rank)`,
  tokenized with BOS and truncated to 1,024 tokens, and run through the model (bfloat16) and the
  SAE (float32). Activations on special tokens are set to 0.
- `fig_maxact_docs.py`: six panels given as latent:document pairs, 6776:14009, 9384:252842,
  11147:198927, 6369:317806, 1032:295628, 4436:24195. The documents were chosen by hand from each
  latent's 50; they are at positions 30, 9, 45, 20, 35 and 14 (from 0) of those lists. A panel shows
  the whole 1,024-token prefix without BOS. A token with activation a > 0 gets a background of
  opacity 0.12 + 0.83 a / a_max, where a_max is that latent's largest activation in the document.

## Data

Committed:

- `data/pca/hex_gemma-2-9b/gemma-2-9b-hex.json`, `data/pca/hex_qwen3-8b/Qwen3-8B-Base-hex.json`:
  outputs of `harvest_hex_pca.py`.
- `data/fourier/<corpus>/<org--model>/metadata.json` for the 17 harvests.
- `data/hex_tiling/layer11_width_16k_l0_118/gemma-2-9b-tiling.json`: output of `hex_tiling.py`.
- `data/community/communities_res117.json`, `communities_res116p59.json`, `communities.json`:
  outputs of `find_community.py` (commands in the table above).
- The data each figure script inlines into its HTML: `data/gemma-2-9b-hex-c10to80.json`,
  `data/qwen3-8b-hex-c10to80.json`, `data/fourier-spectrum-hex-vs-prose-gemma-2-9b-layer12.json`,
  `data/hex-periodic-planes-gemma-2-9b-layer12.json`, `data/hex-fourier-heatmap-and-plane.json`,
  `data/fourier-heatmaps-digits-hex-letters.json`.

Not committed, to be regenerated:

- `data/fourier/<corpus>/<org--model>/data.npz` (17 files, 624 MB in total; 2.4 to 83 MB each):
  `harvest_fourier.py` or `harvest_fourier_all.py`. Raw activations are not stored, so
  regeneration needs forward passes.
- `data/hex_tiling/layer11_width_16k_l0_118/harvest.npz` (12 MB): `hex_tiling.py`.
- `data/community/leiden_partition_res117.npz`: `find_community.py`.
- `data/community/top_docs_c224_top50.json` (17 MB, verbatim documents from The Pile):
  `harvest_top_docs.py`.
- `data/fourier/logs/`: one log per job of `harvest_fourier_all.py`.

`widgets/` holds the JavaScript that the figure scripts inline: `layer-panel.js`
(centroids by layer), `spectrum-panel.js`, `plane-panel.js`, `heatmap-plane-panel.js`,
`heatmap-panel.js`.
