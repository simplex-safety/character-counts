# sae_tiling

These experiments study how Gemma Scope sparse autoencoders (SAEs) tile the character count
manifold of Gemma-2-9B at layer 11. `tiling.py` records, for one SAE, how often every latent fires
at each character count on wrapped prose, selects the latents that tile the manifold, and writes
the tiling figure. The `fig_*` scripts combine the results of several such runs (across SAE
sparsity and dictionary size), show the selected latents on one document, and show how three of
the latents respond to document width as well as character count.

## Figures

All commands are run from the repository root. Figures are written to `sae_tiling/figures/`.

| Blog figure file | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `char-count-tiling-gemma-2-9b-width_16k_l0_118_c10to150w160.html` | Centroids for character counts 10-150 in PCs 1-3, the decoder directions of the 20 selected latents of the 16k / L0 118 SAE, the centroids reconstructed from those latents alone, and the latents' tuning curves | `uv run sae_tiling/tiling.py` (run 1 below) | GPU. 2,800 forward passes, about 2 minutes on an idle machine, plus model loading | gemma-2-9b, the SAE and the dataset from the Hugging Face hub; `prose_character_count/data/gemma-2-9b-double-c10to150-w160.json` |
| `char-count-document-gemma-2-9b-width_16k_l0_118_c10to150w160-blog.html` | Activations of the same 20 latents on the tokens of one document of width 150 | run 1, then `uv run sae_tiling/fig_document.py`; or only `uv run sae_tiling/fig_document.py --skip-harvest` | GPU, one forward pass plus model loading. With `--skip-harvest`: CPU, seconds | `data/width_16k_l0_118_c10to150w160/gemma-2-9b-tiling.json`; with `--skip-harvest` only `data/document/gemma-2-9b-doc.json` |
| `tiling-l0-width-grid-gemma-2-9b.html` | Tuning curves of the selected latents for six SAEs: 16k latents at L0 10, 60, 255 and 131k latents at L0 9, 49, 162 | runs 2-7, then `uv run sae_tiling/fig_l0_width_grid.py` | GPU for the six runs (2-3 minutes of forward passes each). The figure script is CPU, seconds | the six `data/<run>/gemma-2-9b-tiling.json` |
| `tuning-curves-by-width-gemma-2-9b-layer11-l0118-774-8998-922.html` and `width-count-heatmaps-gemma-2-9b-layer11-l0118-774-8998-922.png` | Firing probability of latents 774, 8998 and 922 (16k / L0 118 SAE) against character count for several document widths, and as heatmaps over (count, width) and (count, characters remaining) | run 1, `uv run sae_tiling/harvest_width_tuning.py`, `uv run sae_tiling/fig_width_tuning.py` | GPU for the harvest: 11,430 forward passes, about 10 minutes, and about 10 GB of GPU memory besides the model. The figure script is CPU, seconds | `data/width_16k_l0_118_c10to150w160/gemma-2-9b-tiling.json`; `data/width_tuning/layer11_width_16k_l0_118/harvest.npz` |
| `char-count-tiling-gemma-2-9b-width_16k_l0_118_c1to300.html` | The same quantities as the first figure for character counts 1-300 (27 selected latents) | run 8 | GPU. 3,100 forward passes, about 2.5 minutes, plus model loading | hub inputs as for run 1; `prose_character_count/data/gemma-2-9b-double-c1to300.json` |
| `tiling-across-sparsity-gemma-2-9b-16k-l0-10-60-255.html` | Centroids, reconstruction, decoder directions and tuning curves side by side for the 16k SAEs at L0 10, 60, 255 | runs 2-4, then `uv run sae_tiling/fig_across_sparsity.py` | GPU for the three runs. The figure script is CPU, seconds | the three `data/<run>/gemma-2-9b-tiling.json` |

### The eight tiling runs

Each run writes `data/<run>/harvest.npz`, `data/<run>/gemma-2-9b-tiling.json` and
`figures/char-count-tiling-gemma-2-9b-<run>.html`. Only the figures of runs 1 and 8 are embedded
in the blog.

| # | Run directory | Command |
|---|---|---|
| 1 | `width_16k_l0_118_c10to150w160` | `uv run sae_tiling/tiling.py` |
| 2 | `width_16k_l0_10_c10to150w160` | `uv run sae_tiling/tiling.py --l0 10` |
| 3 | `width_16k_l0_60_c10to150w160` | `uv run sae_tiling/tiling.py --l0 60` |
| 4 | `width_16k_l0_255_c10to150w160` | `uv run sae_tiling/tiling.py --l0 255` |
| 5 | `width_131k_l0_9_c10to150w160` | `uv run sae_tiling/tiling.py --sae-width 131k --l0 9 --width-max 161` |
| 6 | `width_131k_l0_49_c10to150w160` | `uv run sae_tiling/tiling.py --sae-width 131k --l0 49 --width-max 161` |
| 7 | `width_131k_l0_162_c10to150w160` | `uv run sae_tiling/tiling.py --sae-width 131k --l0 162 --width-max 161` |
| 8 | `width_16k_l0_118_c1to300` | `uv run sae_tiling/tiling.py --min-count 1 --max-count 300 --width-max 330 --docs-per-width 10 --tag c1to300` |

The defaults of `tiling.py` are layer 11, 16k latents, L0 118, counts 10-150, widths 20-159
(`--width-max 160`; the upper bound is exclusive), 20 documents per width, tag `c10to150w160`.
Add `--device cuda:N` to choose a GPU. Add `--skip-harvest` to redo the selection and the outputs
from an existing `harvest.npz` without running the model (the other arguments must be the same
as for the harvest).

## Setup as implemented

### Corpus

- Source: the Hugging Face dataset `agentlans/project-gutenberg-top100`, config `en`, split
  `train` (224,639 rows). Rows with more than 50 whitespace-separated words are kept as
  paragraphs (69,617).
- `random.seed(0)`, then the paragraph list is shuffled once. For each width in increasing order
  the scan order is reshuffled and paragraphs are scanned in that order. A paragraph is skipped if
  its longest word is longer than the width or if it has fewer than 5 x width characters.
  Otherwise it is wrapped with `textwrap.wrap(paragraph, width=width)` (default options) and
  becomes a document if it has at least 10 lines. A document is the first 50 lines at most, joined
  with `\n`, with a trailing `\n`. Scanning stops when the width has its number of documents. A
  paragraph can be used at several widths.
- The corpus depends on the row order of the dataset, which is loaded without a pinned revision.
  The numbers below were obtained with revision `e77c1008a68297b23b06dfcac015e5764a304255`
  (2025-05-11, the latest at the time of writing).

| Runs | Widths | Documents per width | Documents | Counts | Counted tokens |
|---|---|---|---|---|---|
| 1-4 (16k SAEs, counts 10-150) | 20-159 | 20 | 2,800 | 10-150 | 630,192 |
| 5-7 (131k SAEs) | 20-160 | 20 | 2,820 | 10-150 | 636,979 |
| 8 (16k / L0 118, counts 1-300) | 20-329 | 10 | 3,100 | 1-300 | 1,269,595 |
| `harvest_width_tuning.py` | 20-400 | 30 | 11,430 | 10-400 | 5,291,468 |

The setup differs between figures in these ways:

- The two rows of the grid figure come from different corpora: the 16k row from widths 20-159,
  the 131k row from widths 20-160. The first 2,800 documents are the same in both; the 131k
  corpus has 20 more documents (width 160).
- The counts 1-300 figure uses 10 documents per width; all other tiling runs use 20.
- The tuning curves in the document figure come from a harvest over widths 20-160 (see below).
- The width tuning figures use 30 documents per width.

### Model, hook point and tokens

- Model: `google/gemma-2-9b` loaded in `bfloat16`, one document per forward pass, no padding. The
  tokenizer adds BOS.
- Activations: the output of decoder block 11 (`model.model.layers[11].output[0]`, blocks indexed
  from 0), that is the residual stream after block 11. They are cast to float32 for the SAE.
  Per-count sums are accumulated in float64 and stored as float32.
- Newline tokens are all vocabulary tokens whose decoded string contains `\n`.
- Tokens included: the walk over a document starts at its third newline token, so the tokens of
  the first three lines are excluded. Documents with fewer than three newline tokens are skipped.
  Newline tokens and BOS are never included.
- Character count of a token: the running sum of `len(tokenizer.decode([token]))` since the last
  newline, including the token itself (and its leading space). A newline token resets the count to
  the number of characters after its last `\n`.
- A token is counted if its character count is in the count range. No minimum number of tokens per
  count is required. In runs 1-4 every count from 10 to 150 occurs, with 469 to 9,523 tokens
  (median 4,173).

### SAEs

`sae_lens` release `gemma-scope-9b-pt-res`, ids `layer_11/width_16k/average_l0_{10,60,118,255}` and
`layer_11/width_131k/average_l0_{9,49,162}`. A latent fires on a token if its activation from
`sae.encode` is greater than 0.

### Latent selection (`tiling.py`)

Computed over the counted tokens of one run:

1. Firing frequency: the number of counted tokens on which the latent fires, divided by the
   number of counted tokens. Keep the top `K_f = 8000` latents (`--k-freq`).
2. Decoder direction: PCA with 6 components (`sklearn.decomposition.PCA(n_components=6)`, default
   solver, after `np.random.seed(0)`) is fit on the centroids, the mean residual vector at each
   character count; every count has equal weight. Each decoder row is normalised to unit length
   and projected onto the 6 components; the score is the Euclidean norm of the projection. Keep
   the top `K_pc = 500` latents (`--k-pc`).
3. Mutual information: `I(C; F) / H(F)` in bits, where `C` is the character count, `F` is the
   binary firing variable, and the joint distribution is the empirical one over counted tokens.
   Keep the top `K_nmi = 1000` latents (`--k-nmi`).

A latent is selected if it is in all three sets. The same three values of K are used for the 16k
and the 131k SAEs. The selected latents are ordered by preferred count, the mean of the character
count weighted by the tuning curve.

Numbers of selected latents: 16k SAEs: 8 (L0 10), 14 (L0 60), 20 (L0 118), 25 (L0 255); 131k
SAEs: 8 (L0 9), 15 (L0 49), 16 (L0 162); 27 for the 16k / L0 118 SAE at counts 1-300.

### Quantities in the tiling figures

- Tuning curve: `p(fires | count)` = tokens at that count on which the latent fires / tokens at
  that count.
- Centroids: projections of the per-count mean residual vectors onto PCs 1-3 of the PCA above. The
  sign of each PC is chosen to agree with the layer-11 projections in
  `prose_character_count/data/gemma-2-9b-double-c10to150-w160.json` (`...-c1to300.json` for
  run 8). Only the signs are taken from that file. If it is missing the signs are left as PCA
  returns them.
- Decoder directions: decoder rows (not normalised) projected onto PCs 1-3, drawn from the
  projection of the decoder bias.
- Reconstruction centroids: the mean latent activation vector at each count, with every latent
  outside the selected set set to zero, decoded with the SAE decoder and projected with the same
  PCA.

### Aggregate figures

- `fig_l0_width_grid.py` copies the tuning curves of runs 2-7. The latent highlighted initially
  in each 16k panel is fixed by hand (2444, 8584, 14616). In each 131k panel it is the latent whose
  tuning curve has the highest Pearson correlation with the 16k highlight of the same column.
- `fig_across_sparsity.py` copies the data of runs 2-4 and draws one set of centroids for all
  three. It asserts that the three runs have exactly equal rounded centroid projections, count
  grids and explained variance ratios.

### Document figure (`fig_document.py`)

- The document is the first paragraph, in the seed-0 shuffled paragraph list, that is pure ASCII,
  has no word longer than 150 characters and wraps to at least 20 lines at width 150. Its first 20
  lines are used (687 tokens after BOS). It is selected by this script and is not one of the
  documents of the tiling harvest.
- All tokens of the document after BOS are shown, including those of the first three lines.
- The latent set, colors and tuning curves are copied from the JSON of run 1. The committed
  `data/document/gemma-2-9b-doc.json`, from which the blog figure is built, holds tuning curves
  from a harvest of the same SAE over widths 20-160 (2,820 documents). They belong to the same 20
  latents and differ from the curves of run 1 by at most 0.012.

### Width tuning (`harvest_width_tuning.py`, `fig_width_tuning.py`)

- Corpus as above with widths 20-400, 30 documents per width, counts 10-400; same model, layer,
  token walk and firing definition; SAE `layer_11/width_16k/average_l0_118`.
- The harvest stores the number of tokens and the number of firings of each latent in every
  (width, count) cell: 76,581 populated cells, each with at least 30 tokens.
- Tuning curves: for each width W in 60, 120, 180, 240, 300, 360, firings and tokens are summed
  over the 11 widths W-5 to W+5 at each count, and `p = firings / tokens`. Points with fewer than
  100 pooled tokens are dropped. A curve for width W therefore has points up to count W+5.
- Heatmaps: `p(fires | count, width)` per cell, and the same values re-indexed by characters
  remaining = width - count. Cells with fewer than 20 tokens are left blank. Width is the wrap
  width passed to `textwrap`, not the realised length of each line.
- Latents 774, 8998 and 922 are three of the 20 latents selected in run 1.

## Data

Committed (small JSON):

- `data/<run>/gemma-2-9b-tiling.json` for the eight runs: output of `tiling.py`. These are the
  files whose data is embedded in the published figures.
- `data/gemma-2-9b-tiling-grid.json`, `data/gemma-2-9b-tiling-sparsity.json`: outputs of
  `fig_l0_width_grid.py` and `fig_across_sparsity.py`.
- `data/document/gemma-2-9b-doc.json`: output of `fig_document.py`.
- `data/width_tuning/width-count-tuning.json`: output of `fig_width_tuning.py`.

Not committed (large; regenerate with the commands above):

- `data/<run>/harvest.npz`: 22 MB for the 16k runs at counts 10-150, 44 MB for run 8, 160 MB for
  each 131k run.
- `data/width_tuning/layer11_width_16k_l0_118/harvest.npz`: 33 MB, from `harvest_width_tuning.py`.

The tiling and sparsity figure HTML files load three.js from `https://esm.sh/three@0.160.0` when
viewed. The other figures have no external dependency.

## Reproducibility

- The corpus is deterministic given the dataset revision. A rerun reproduces the document counts
  and the number of counted tokens at every character count exactly.
- The model runs in `bfloat16`, and its activations are not bit-identical across GPU models. Two
  harvests on the same machine give bit-identical per-count residual sums.
- Runs 1, 3, 4 and 8 were rerun with the commands above on a different GPU model (NVIDIA H200)
  from the original runs and compared with the committed JSON. Each rerun selects the same
  latents in the same order and has the same explained variance ratios to four decimals. Tuning
  curve values differ by at most 0.005 (mean absolute difference at most 0.0002; the largest
  difference corresponds to 8 tokens at one count), `I(C; F) / H(F)` by at most 0.0007, centroid
  projections by at most 0.003 and reconstruction centroid projections by at most 0.008, on a
  range of about -16 to 24. The centroids themselves (norms 73 to 83) move by at most 0.03.
- `fig_across_sparsity.py` requires runs 2-4 to have exactly equal rounded centroid projections.
  That holds for the committed JSON and for any three harvests made on the same machine. If only
  some of the three are re-harvested on other hardware, the script stops at its assertion;
  re-harvest all three.
- With the committed `gemma-2-9b-tiling.json` files, the four `fig_*.py` scripts reproduce the
  files in `figures/` and `data/` byte for byte (the heatmap PDF apart from its creation date).
  The two tiling figures (runs 1 and 8) are the widget plus the committed JSON of those runs.
