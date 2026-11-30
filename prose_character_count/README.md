# prose_character_count

Centroids of Gemma-2-9B residual-stream activations by character count on line-wrapped prose. Paragraphs from Project Gutenberg books are wrapped to a fixed line width, the model is run over each document, and the activations at every layer are averaged over all tokens that are the same number of characters into their line. The scripts here produce the example-document widgets, the centroids-by-layer figure, and the appendix figure on how centroid variance is distributed over principal components. The saved centroids are also inputs to `sae_tiling/`, `sae_clustering/`, `hex_periodic/` and `hex_periodic_ablations/`.

All commands are run from the repository root.

## Figures

| Blog figure file (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `wrapped-widths-gemma-2-9b-w20-40-60.html` | Three prose documents wrapped to widths 20, 40 and 60 with token boundaries. A slider highlights every token with a given character count; a checkbox tints tokens by the model's newline probability. | `uv run prose_character_count/wrapped_widths.py` | One GPU. Three forward passes; the run time is dominated by loading the model. `--skip-harvest` rebuilds the HTML from `data/gemma-2-9b-wrapped.json` without a GPU. | `google/gemma-2-9b`, dataset `agentlans/project-gutenberg-top100`, `widgets/wrapped-widths-panel.js` |
| `wrapped-widths-gemma-2-9b-hex-w20-40-60.html` | The same widget on three random hexadecimal documents of widths 20, 40 and 60. | `uv run prose_character_count/wrapped_widths.py --hex` | As above. `--hex --skip-harvest` rebuilds from `data/gemma-2-9b-wrapped-hex.json`. | `google/gemma-2-9b`, `widgets/wrapped-widths-panel.js` |
| `char-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to150-w160.html` (`fig:cc-centroids-twopanel`) | Character count centroids (counts 10-150) projected onto PCs 1-3 and PCs 4-6 of a per-layer PCA, with a layer slider over the 42 layers. | `uv run prose_character_count/centroids_by_layer.py` | One GPU. About 2 minutes of forward passes (2,820 documents) plus model loading. `--skip-harvest` rebuilds the HTML from `data/gemma-2-9b-double-c10to150-w160.json` without a GPU. | `google/gemma-2-9b`, dataset `agentlans/project-gutenberg-top100`, `widgets/layer-panel.js` |
| `centroid-variance-by-pc-gemma-2-9b-c10to150-w160.png` (and `.pdf`; `fig:centroid-variance-by-pc`) | For each layer, the fraction of centroid variance in PC 1, PC 2, PC 3, PCs 4-6 and PCs 7+. | 1. `uv run prose_character_count/harvest_centroids.py` 2. `uv run prose_character_count/fig_variance_by_pc.py` | Step 1: one GPU, about 2 minutes of forward passes plus model loading; if `data/gemma-2-9b-centroids-c10to150-w160.npz` exists it is loaded instead and the step needs no GPU (about 7 CPU-minutes; 25 seconds on a 104-core machine). Step 2: CPU, a few seconds. | Step 1: `google/gemma-2-9b`, dataset `agentlans/project-gutenberg-top100`. Step 2: `data/centroid-spectrum-gemma-2-9b-c10to150-w160.json` |

`centroids_by_layer.py --extended` produces no blog figure. It writes `data/gemma-2-9b-double-c1to300.json` (counts 1-300, widths 20-329; about 5 minutes of forward passes over 6,200 documents), which `sae_tiling/` reads to align PC signs in its counts 1-300 run.

The HTML figures inline their widget code and data. The layer-slider widget imports Three.js from `https://esm.sh/three@0.160.0`, and the wrapped-width figures load the Commit Mono font stylesheet from jsdelivr, so viewing them needs network access (the font falls back to the system monospace font).

`fig_variance_by_pc.py` asks matplotlib for Times New Roman, then Nimbus Roman, then DejaVu Serif. The committed PNG and PDF were rendered with Nimbus Roman. With a different font the text and the image size change slightly (1638 x 590 pixels with DejaVu Serif instead of 1637 x 585); the bars are drawn from the same data.

## Setup as implemented

### Model and hook point

- Model: `google/gemma-2-9b`, loaded with `dtype=torch.bfloat16`. The model and the dataset are loaded by hub name with no pinned revision.
- `centroids_by_layer.py` and `harvest_centroids.py` run the model through nnsight and save `model.model.layers[l].output[0]` for `l = 0, ..., 41`: the residual stream at the output of decoder block `l`. Layers are zero-indexed, so layer 0 is the output of the first block. The embedding output is not captured.
- One document per forward pass, no padding. Documents are tokenized with `add_special_tokens=True`, so a BOS token is prepended.
- No sparse autoencoder is used in this directory.

### Prose corpus (`centroids_by_layer.py`, `harvest_centroids.py`)

- Source: Hugging Face dataset `agentlans/project-gutenberg-top100`, config `en`, split `train`. Each row's `text` is treated as a paragraph. Paragraphs with more than 50 whitespace-separated words are kept.
- Seed: `random.seed(0)`. The kept paragraphs are shuffled once. For each width, in increasing order, a list of paragraph indices is reshuffled (the same list object is reshuffled again for the next width) and scanned in that order.
- Widths: 20, 21, ..., 160 (141 widths). With `--extended`: 20, 21, ..., 329 (310 widths).
- A paragraph is skipped at width `w` if its longest word has more than `w` characters or if it has fewer than `10 * w // 2` characters. Otherwise it is wrapped with `textwrap.wrap(paragraph, width=w)` (default options) and kept if it wraps to at least 10 lines. The document is the first 50 lines at most, joined with `"\n"`, with a trailing `"\n"`.
- 20 documents per width: 2,820 documents (6,200 with `--extended`). A paragraph can be used at more than one width.

### Which tokens are counted, and the character count

- Newline tokens are all vocabulary tokens whose decoded string contains `"\n"`.
- The token walk starts at the third newline token of the document, so tokens on the first three lines are excluded. Documents with fewer than three newline tokens are skipped.
- The character count starts at 0. For a newline token the count is reset to the number of characters after its last `"\n"`, and the token is not added to any centroid. For any other token, the length of its decoded string is added to the count (this includes a leading space), and the token is then recorded under the new count. The count of a token therefore includes that token's own characters.
- A token is recorded only if its count lies in the count range: 10 to 150 by default, 1 to 300 with `--extended`. The BOS token is never recorded.
- There is no minimum number of tokens per count. `centroids_by_layer.py` keeps a count if it has at least one token; `harvest_centroids.py` keeps a count if it has at least one token in each half of the documents. In the default corpus all 141 counts are present, with 636,979 recorded tokens in total: between 521 (count 150) and 9,575 (count 10) tokens per count, median 4,215.

### Centroids and PCA (`centroids_by_layer.py`)

- For every layer and count, activations are cast to float32 and summed on the GPU. The sums are converted to float64 and divided by the number of tokens to give the centroid.
- At each layer, scikit-learn `PCA(n_components=6)` is fit to the centroids of that layer (141 points by default). Each count is one point, so counts are weighted equally regardless of how many tokens they have.
- PC signs are aligned across layers: a PC is negated if its projections have a negative dot product with the same PC's aligned projections at the previous layer. PC 3 is then negated at every layer for display.
- Projections are rounded to 2 decimals and explained-variance ratios to 4 decimals. The JSON also stores the highlighted layer band (11-14) and the layer shown on load (11).

### Full centroids and spectrum (`harvest_centroids.py`, `fig_variance_by_pc.py`)

- Same corpus, token walk and count range (10-150) as the default of `centroids_by_layer.py`, in a separate model run. Sums are kept separately for even- and odd-indexed documents. Documents are ordered by width with 20 per width, so each width contributes 10 documents to each half.
- The npz stores the float32 sums with shape (2 halves, 42 layers, 151 counts, 3,584 dimensions) and the token counts with shape (2, 151).
- The centroid of a count is the sum over both halves divided by the total number of tokens. At each layer the eigenvalues of the centroid covariance are `s_i^2 / (n - 1)`, where `s_i` are the singular values of the centred 141 x 3,584 centroid matrix and `n = 141`; 140 eigenvalues are stored per layer. The same computation on half the difference of the two half-centroids gives the stored noise eigenvalues.
- `fig_variance_by_pc.py` divides each layer's eigenvalues by their sum over all 140 and stacks the fractions for PC 1, PC 2, PC 3, PCs 4-6 and PCs 7+.

### Example documents (`wrapped_widths.py`)

- Widths 20, 40 and 60; 16 lines per document.
- Prose: the same dataset, 50-word filter, seed and initial shuffle as above. For each width in turn, the paragraphs are scanned in shuffled order, skipping paragraphs already used for an earlier panel, paragraphs with non-ASCII characters and paragraphs with a word longer than the width. Among the paragraphs that wrap to at least 16 lines, the one at zero-based index 3, 2 and 1 (for widths 20, 40 and 60) is taken and truncated to 16 lines. The indices were chosen by hand.
- Hex (`--hex`): after `random.seed(0)`, each document is 16 lines of exactly `width` characters drawn with `random.choice("0123456789abcdef")`. The width-40 document is upper-cased; the other two are lower case.
- Every token after BOS is shown, including those on the first three lines. The character count is defined as above, starting from 0 at the start of the document.
- Newline probability: the model is run with a plain forward pass (no nnsight). Logits are cast to float32 and passed through a softmax over the vocabulary, and the probabilities of all newline tokens (as defined above) are summed. The value shown for a token is taken from the position before it, so it is the probability the model assigned to a newline at that token's position given the preceding context. Values are rounded to 4 decimals.

### Differences between the figures

- The example documents are not drawn from the 2,820-document corpus. The prose panels use the same shuffled paragraphs but a different selection rule (ASCII only, at least 16 lines, truncated to 16 lines, hand-chosen indices, no reshuffle per width). The hex panels are generated by `wrapped_widths.py` itself and are not taken from the hex corpus used in `hex_periodic/`.
- The centroids-by-layer figure and the variance-by-PC figure come from two separate model runs over the same corpus, with float32 sums accumulated in a different grouping (one sum per count, against one sum per count and document half). Recomputing the per-layer PCA from the npz reproduces the explained-variance ratios in the committed `gemma-2-9b-double-c10to150-w160.json` to within 0.0001 at all layers. The projections agree to within 0.03 at layers 0-29 (0.01 at layers 11-14), 0.21 at layers 30-40 and 0.78 at layer 41, where PC 1 projections reach 127 and PC 4 projections reach 13.
- The centroids-by-layer figure reports explained-variance ratios for PCs 1-6 only; the variance-by-PC figure uses all 140 eigenvalues.

## Data

Committed in `data/`:

| File | Written by | Contents |
|---|---|---|
| `gemma-2-9b-double-c10to150-w160.json` (209 KB) | `centroids_by_layer.py` | `counts` (10-150) and, for each of 42 layers, `proj` (141 x 6) and `evr` (6) |
| `gemma-2-9b-double-c1to300.json` (442 KB) | `centroids_by_layer.py --extended` | the same for counts 1-300 (300 x 6 per layer) |
| `centroid-spectrum-gemma-2-9b-c10to150-w160.json` (253 KB) | `harvest_centroids.py` | `signal_eigenvalues` and `noise_eigenvalues` (42 x 140 each) and per-layer summary statistics |
| `gemma-2-9b-wrapped.json` (8 KB), `gemma-2-9b-wrapped-hex.json` (22 KB) | `wrapped_widths.py`, `wrapped_widths.py --hex` | per panel: `width`, `tokens`, `token_counts`, `nl_probs` |

Not committed (large; regenerate):

| File | Size | How to regenerate |
|---|---|---|
| `gemma-2-9b-centroids-c10to150-w160.npz` | 182 MB | `uv run prose_character_count/harvest_centroids.py` (one GPU, about 2 minutes of forward passes plus model loading) |

`harvest_centroids.py` loads the npz if it is present and only runs the model if it is absent; delete the file to force a new harvest. The script rewrites the spectrum JSON in both cases.
