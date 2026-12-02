# hex_periodic_ablations

On documents of random hexadecimal characters, the residual stream of Gemma-2-9B contains planes in
which the character count of the current line moves around a circle with period 8 and with period 4
(see `hex_periodic/`). The scripts in this directory remove those planes, and several comparison
subspaces, from the residual stream during the forward pass and measure how the model's probability
of predicting a newline changes. There are two experiments: hex documents whose line width varies
from line to line (the model cannot know where a line ends, only that it ends at a multiple of some
factor), and hex documents in which every line has the same width.

## Figures and commands

All commands are run from the repository root. `run_*.py` scripts need one GPU (default device
`cuda:0`, change with `--device`); runtimes below are for the forward passes and exclude loading the
model. `fig_*.py` scripts run on a CPU in seconds.

| Blog figure (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `periodic-ablation-variable-width-gemma-2-9b.html` | P(newline) at every character count 1-64 on hex lines with widths drawn from 16, 24, ..., 64, with nothing ablated, both planes ablated, each plane ablated alone, and, as a control, random 4d subspaces inside the top 50 raw PCs of 1,600 other documents with the prose PCs and both planes preserved (the mean over 10 draws) | `uv run hex_periodic_ablations/run_variable_width.py --pc-pools 50 --pc-draws 10 --pc-docs 1600`<br>`uv run hex_periodic_ablations/fig_variable_width.py` | GPU, about 6 min<br>CPU | hex centroids, prose centroids (see below) |
| `periodic-ablation-variable-width-factors-gemma-2-9b.html` | The same experiment for line widths that are multiples of X = 7, 8, 9, 10 (one panel per X; nothing ablated, both planes, each plane alone, no random control), and the mean log-odds rise at a line end for each X | `uv run hex_periodic_ablations/run_variable_width.py --pc-pools 50 --pc-draws 10 --pc-docs 1600`<br>`uv run hex_periodic_ablations/run_variable_width.py --factor 7 --pc-pools 50 --pc-draws 10 --pc-docs 1600`<br>the same with `--factor 9` and `--factor 10`<br>`uv run hex_periodic_ablations/fig_variable_width_factors.py` | GPU, about 6 min per factor<br>CPU | hex centroids, prose centroids |
| `periodic-ablation-newline-gemma-2-9b-width48.html` | P(newline) at character counts 45-48 of 48-character hex lines, with nothing ablated, the period-8 and period-4 planes ablated, the period-8 and period-4 frequency bands ablated, and three other 12d count-dependent subspaces ablated | `uv run hex_periodic_ablations/run_fixed_width.py`<br>`uv run hex_periodic_ablations/fig_fixed_width.py` | GPU, about 1 min, plus 31 eigendecompositions of 3584 x 3584 matrices on the CPU<br>CPU | hex centroids, prose centroids |

Two more scripts produce numbers that the post quotes without a figure:

| Script | What it measures | GPU and rough runtime | Output |
|---|---|---|---|
| `uv run hex_periodic_ablations/run_fixed_width_unprojected.py` | Width-48 documents; planes fitted by least squares and ablated with and without the prose projection; top PCs of the hex centroids; random controls | GPU, about 45 s | `data/fixed_width/curves.json` |
| `uv run hex_periodic_ablations/run_fixed_width_other_widths.py` | The same conditions on line widths 30, 35, ..., 80 | GPU, about 80 s | `data/fixed_width/curves_widths.json` |

Inputs from other directories, read by all four `run_*.py` scripts:

- `hex_periodic/data/fourier/hex/google--gemma-2-9b/data.npz`: hex character count centroids, written
  by `uv run hex_periodic/harvest_fourier.py --model gemma-2-9b --corpus hex` (GPU; see
  `hex_periodic/README.md`).
- `prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz`: prose character count
  centroids, written by `uv run prose_character_count/harvest_centroids.py` (GPU; see
  `prose_character_count/README.md`).

Both must exist before any `run_*.py` script here is run.

The three fixed-width scripts use `nnsight`; `run_variable_width.py` uses PyTorch forward hooks only.
The model `google/gemma-2-9b` is loaded from the Hugging Face hub in bfloat16 (gated weights).
`run_variable_width.py` takes other locations for the two centroid files and for the model with
`--hex-centroids`, `--prose-centroids` and `--model` (a local folder of the weights).

## Setup as implemented

### Centroids the subspaces are built from

- **Hex centroids.** `mean_activations` in the hex `data.npz` has shape (42 layers, 64 counts, 3584):
  the mean output of every decoder block at character counts 12-75. They come from 1,600 fixed-width
  hex documents (widths 20-99, 20 documents per width, 30 lines each, `random.Random(0)`). Each of
  those documents is either all lowercase or all uppercase, and the centroids use tokens after the
  third newline (line 4 onward). Layer index L means the output of block L, the point at which the
  ablation is applied.
- **Prose centroids.** `sums` (2 document halves, 42, 151, 3584) and `counts` in the prose npz. The
  scripts add the two halves and divide, keeping counts 10-150:
  `sums.sum(0)[:, 10:151] / counts.sum(0)[10:151]`, 141 centroids per layer. They come from Project
  Gutenberg paragraphs wrapped to widths 20-160 (20 documents per width).

All arithmetic on centroids is in float64. Subspaces are built separately at each layer 6-36.

### Subspaces

Let `Xc` be the 64 hex centroids at one layer minus their mean over counts, and `c` = 12, ..., 75.

- **Period-P plane, least squares** (`run_variable_width.py`, `run_fixed_width_unprojected.py`,
  `run_fixed_width_other_widths.py`). Regress `Xc` on the two columns `cos(2 pi c / P)` and
  `sin(2 pi c / P)` (no intercept) with `np.linalg.lstsq`. The two coefficient vectors are directions
  in the residual stream; a QR decomposition orthonormalizes them. "Both planes" (`periodic4`) is the
  QR of the four coefficient vectors for P = 8 and P = 4, a 4d subspace.
- **DFT span** (`run_fixed_width.py`). `F = np.fft.rfft(Xc, axis=0)` along the count axis. Index k
  has period 64 / k, so k = 8 is period 8 and k = 16 is period 4. `span(ks)` is the QR of the real
  parts and the imaginary parts of `F[k]` for k in `ks`. `planes4 = span([8, 16])`.
- **These give the same planes.** The 64 counts cover whole periods of 8 and 4, so the least-squares
  coefficients are linear combinations of the real and imaginary parts of `F[8]` and `F[16]`. The
  projectors of the least-squares 4d subspace and of `span([8, 16])` agree to within 2e-15 at every
  layer 6-36, before and after the prose projection.
- **Bands** (`bands12`). `span([7, 8, 9, 15, 16, 17])`: the period-8 and period-4 frequencies and
  their neighbours, 12 dimensions.
- **Other count-dependent sets**, 12 dimensions each: `offA12_orth` = `span([10, 11, 12, 19, 20, 21])`,
  `offB12_orth` = `span([5, 6, 10, 11, 13, 14])`, `offC12_orth` = `span([19, 21, 22, 23, 25, 26])`.
  The sets share frequencies (10 and 11 are in A and B; 19 and 21 are in A and C). Single-frequency
  planes `k1_orth`, `k5_orth`, `k13_orth`, `k22_orth` (k = 1, 5, 13, 22; 2d each) are also run.
- **Token-PC controls** (`run_fixed_width.py`). A first pass without ablation over the 40 test
  documents accumulates, per layer, the second-moment matrix `C` of the token activations around the
  hex centroid mean (non-newline tokens from line 3 on; float32 on the GPU, then float64). The top-50
  eigenvectors of `C` are the token PCs. `tokpc2_0`, `tokpc2_1`, `tokpc2_2` (2d) and `tokpc12_0`,
  `tokpc12_1` (12d) are random subspaces inside their span: a Gaussian (dim, 50) matrix times the 50
  PCs, orthonormalized.
- **Isotropic random controls.** `iso2_0` (`run_fixed_width.py`): a Gaussian (2, 3584) matrix,
  orthonormalized. In `run_fixed_width.py` one `np.random.default_rng(0)` is used, and at each layer
  the draws are made in the order `tokpc2_0`, `tokpc2_1`, `tokpc2_2`, `tokpc12_0`, `tokpc12_1`,
  `iso2_0`. `random2` and `random4` (the other three scripts): one `np.random.default_rng(0)`,
  created before the loop over layers, draws at each layer a Gaussian (3584, 2) matrix and then a
  Gaussian (3584, 4) matrix, each orthonormalized by QR. `run_variable_width.py` makes the same two
  draws and discards the first, so its `random4_perp` subspaces are the ones of
  `run_fixed_width_unprojected.py`. `random4_fixed`: one 4d subspace from
  `np.random.default_rng(1)`, used at every layer.
- **Raw-PC controls** (`run_variable_width.py --pc-pools N ... --pc-draws D`). A first, clean pass over
  the 200 test documents (or, with `--pc-docs M`, over M other documents: drawn as the test documents of
  factor 8 are, widths 16, 24, ..., 64 whatever `--factor` is, from `random.Random(--pc-docs-seed)`, default
  1, so they are other documents than the test ones and the same for every factor) accumulates, per layer, the covariance of the token activations around their
  own mean (non-newline tokens from line 3 on; float32 on the GPU, then float64); its eigenvectors
  (`torch.linalg.eigh` in float64) are the raw PCs. `rawpc4_top<N>_s<s>` is a random 4d subspace
  inside the span of the top N raw PCs (a Gaussian (4, N) matrix times the N PCs, orthonormalized),
  with the prose subspace and both prose-projected planes (`periodic4_perp`) projected out together
  and the basis re-orthonormalized, so the ablation leaves the prose subspace and both planes
  untouched. Each (N, s) has its own `np.random.default_rng([1, N, s])` (`--pc-seed` 1), drawn from at
  every layer in turn. `--pc-center centroid-mean` takes the eigenvectors of the second moment around
  the hex centroid mean instead, as `run_fixed_width.py` does (`tokpc4_top<N>_s<s>`); that matrix
  also holds the offset between these lowercase tokens' mean and the hex centroid mean, whose
  corpus mixes lowercase and uppercase documents. The figure uses N = 50, 10 draws and 1,600 other documents and shows, at
  every count, the mean over the draws of their mean P(newline) (`fig_variable_width.py`; its hover
  gives the standard error over the 10 draws).
- **Hex PCs** (`hex_top5`, `hex_top10`): the top 5 or 10 right singular vectors of `Xc`.
- **Polynomial-protected planes** (`period8_prot`, `period4_prot`, `periodic4_prot`): the
  least-squares planes with the span of a degree-5 polynomial fit of `Xc` (in the standardized count)
  projected out. No quoted number uses these.

`run_fixed_width.py` stores, for every condition and layer, the share of the basis that survived the
projections (`survived`), its overlap with the bands (`in_bands`), the share of the centroid variance
it contains (`centroid_var_removed`) and the share of the token second moment it contains
(`activation_share` = tr(V C V^T) / tr(C)).

### Prose projection

At each layer, the prose subspace is the span of the top 10 right singular vectors `U` of the 141
prose centroids minus their mean. A subspace with orthonormal rows `V` is replaced by the QR of
`V - (V U^T) U`.

- Applied to: every `*_perp` condition, `planes4` and `bands12`.
- The other sets of `run_fixed_width.py` (`off*12_orth`, `k*_orth`, `tokpc*`, `iso2_0`) have the
  prose subspace and the prose-projected bands projected out together (the QR of the two stacked is
  the subspace removed).
- Not applied to: `period8`, `period4`, `periodic4`, `hex_top5`, `hex_top10`, `random2`, `random4`,
  `random4_fixed` and the `*_prot` conditions of `run_fixed_width_unprojected.py` and
  `run_fixed_width_other_widths.py`.

`run_fixed_width.py --protect both` additionally projects the degree-5 polynomial span out of every
subspace and writes `curves_orth.json`. The default is `--protect prose`, and nothing in the post
uses the other setting.

### Intervention

For a subspace with orthonormal rows `V_L` at layer L, the output `h` of decoder block L is replaced
by

    h - ((h - mu_L) V_L^T) V_L

where `mu_L` is the unweighted mean of the 64 hex centroids at layer L. The arithmetic is in float32
and the result is cast back to bfloat16. This is applied at L = 6, ..., 36 (31 blocks, 0-indexed) in
the same forward pass, each layer with its own subspace, at every position of the sequence including
the BOS token and the newline tokens. Each condition is one forward pass per document; the run
without ablation is a separate pass.

### P(newline)

The newline set is every vocabulary id whose decoding (`tokenizer.decode([id])`) contains `"\n"`.
P(newline) at a position is the softmax probability of the next token summed over this set.

### Test documents

All test documents are generated by the scripts, are lowercase (alphabet `0123456789abcdef`), and
have every line followed by `"\n"`. They are tokenized with the BOS token. They are not drawn from
the corpus the centroids come from.

| Script | Documents | Lines | Line widths | Random generator |
|---|---|---|---|---|
| `run_variable_width.py` | 200 | 30 | each line drawn uniformly and independently from 2X, 3X, ..., 8X, where X = `--factor` (default 8: 16, 24, ..., 64) | one `random.Random(0)` for all documents; per line, `choice` of the width, then `choice` of each character |
| `run_fixed_width.py` | 40 | 30 | 48 | global `random.seed(11)`, `random.choice` of each character |
| `run_fixed_width_unprojected.py` | 40 | 30 | 48 | global `random.seed(11)`; the same 40 documents as `run_fixed_width.py` |
| `run_fixed_width_other_widths.py` | 66 (6 per width) | 30 | 30, 35, ..., 80, one width per document | global `random.seed(11)`; documents generated in order of width |

The four variable-width runs (X = 7, 8, 9, 10) all use seed 0. The ablated planes are the period-8
and period-4 planes for every X.

### Character count, grouping and lines used

- The character count of a token is the number of characters on its line up to and including that
  token. P(newline) at that token is the prediction for the next token, so the token with count
  equal to the line width is the one that should predict the newline.
- Only tokens that are not newline tokens are measured, and only from the third line on (tokens
  after the second newline). `run_variable_width.py` saves the tokens of every line and the
  `line >= 3` filter is applied in its summary and in the figure scripts; the fixed-width scripts
  apply the filter when recording.
- Tokens are pooled over documents and lines and grouped by character count
  (`run_fixed_width_other_widths.py`: by characters remaining, `rel = width - count`, for
  rel = 0, ..., 11, pooled over widths). Reported values are the mean over tokens and the standard
  error `std / sqrt(n)` with the population standard deviation.
- Gemma's tokenizer sometimes merges two to four hex characters into one token, so not every count
  is a token boundary on every line. On the width-48 documents there are 1,120 tokens at count 48
  (40 documents x 28 lines) and 978 at count 47. The value quoted for "the previous position" is the
  mean at character count 47.
- The centroids and the test measurements differ in two ways: the centroid corpus mixes lowercase
  and uppercase documents and uses lines 4 onward, and the test documents are lowercase and measured
  from line 3.

### Log-odds statistic

`fig_variable_width_factors.py` computes, for each factor X and each condition:

    mean[c]  = mean of P(newline) over tokens on lines >= 3 with character count c
    jump(w)  = logit(mean[w]) - logit(mean[w - 1]),   logit(p) = ln(p / (1 - p))
    reported = mean of jump(w) over the line ends w = 2X, 3X, ..., 7X

The last line end 8X is left out, because every line that reaches it ends there. The statistic is a
difference of logits of mean probabilities, not a mean of per-token logit differences. `mean[w]`
pools the tokens of lines that end at w with those of longer lines, and `mean[w]` and `mean[w - 1]`
are over different tokens (for X = 8: 4,971 tokens at count 16 and 4,910 at count 15). The value is
stored as `jump` (3 decimals) in `data/gemma-2-9b-variable-width-factors.json`.

`summary*.json`, written by `run_variable_width.py`, holds `logodds_jump`, the same `jump(w)` at all
seven line ends including 8X. Its mean over the seven is 2.81 without ablation at X = 8, which is not
the number the post quotes.

### Differences between the variable-width and fixed-width experiments

| | `run_variable_width.py` | `run_fixed_width*.py` |
|---|---|---|
| Hooking | PyTorch forward hooks on `model.model.layers[L]` that return the edited output | `nnsight` trace with an in-place write to `model.model.layers[L].output[0]` |
| Softmax | logits cast to float32 first | computed in bfloat16, then cast; probabilities near 1 are resolved in steps of 1/256 |
| Documents | `random.Random(0)`, 200 documents, width drawn per line | global `random.seed(11)`, 40 documents of width 48 (66 for the other widths) |
| Plane fit | least squares | DFT span in `run_fixed_width.py`, least squares in the other two (same planes) |
| Newline tokens in the document | asserted to be exactly `"\n"`, at the recorded line width | any token whose decoding contains `"\n"` |
| Random control | the figure: random 4d subspaces inside the top 50 raw PCs (token covariance of 1,600 other documents), prose subspace and both planes projected out, 10 draws; `random4_perp` (random 4d subspace per layer, prose-projected) is still run | `iso2_0`, `tokpc*` in `run_fixed_width.py`; `random2`, `random4`, `random4_fixed`, `random4_perp` in the other two |
| Saved output | per token and condition, the probability of a newline and the log-probability of the token that came next (`results*.npz`) | mean, standard error and n per character count (JSON) |

The fixed-width figure shows no random control. The width-48 figure and its quoted numbers come from
`run_fixed_width.py`; the numbers for "without the prose projection" and "top 10 principal
components" come from `run_fixed_width_unprojected.py`, on the same 40 documents (P(newline) at count
48 without ablation is 0.98755 in both files). The check on other line widths ran only the conditions
of `run_fixed_width_unprojected.py`: the bands and the other 12d subspaces were not run there.

### Numbers quoted in the post

| Quoted | Value in the data | Script | Data file and key |
|---|---|---|---|
| 200 documents, 30 lines, widths 16, 24, ..., 64 | 200, 30, [16, ..., 64] | `run_variable_width.py` | `data/variable_width/results.npz` (`doc`, `line`, `widths`) |
| Log-odds rise at a line end about 2.5 without ablation (about 2.6 in the paragraph on other factors) | 2.557 | `run_variable_width.py`, `fig_variable_width_factors.py` | `data/gemma-2-9b-variable-width-factors.json`, panel X = 8, `clean.jump` |
| About 0.1 with both planes ablated | 0.126 | same | same, `periodic4_perp.jump` |
| About 1 for factors 7, 9, 10 without ablation | 0.844, 0.796, 1.134 | `run_variable_width.py --factor 7/9/10`, `fig_variable_width_factors.py` | same, panels X = 7, 9, 10, `clean.jump` |
| 40 documents, 30 lines, width 48 | 40, 30, 48 | `run_fixed_width.py` | `data/fixed_width/curves_orth_prose.json` |
| 0.99 at the newline position without ablation | 0.9875 | `run_fixed_width.py` | `curves_orth_prose.json`, `clean`, count 48 |
| 0.84 with the planes ablated | 0.8364 | `run_fixed_width.py` | `curves_orth_prose.json`, `planes4`, count 48 |
| 0.12 one position earlier | 0.1213 | `run_fixed_width.py` | `curves_orth_prose.json`, `planes4`, count 47 |
| 0.49 with the bands ablated | 0.4907 | `run_fixed_width.py` | `curves_orth_prose.json`, `bands12`, count 48 |
| 0.50-0.53 for other 12d subspaces | 0.4965, 0.5216, 0.5257 | `run_fixed_width.py` | `curves_orth_prose.json`, `offB12_orth`, `offC12_orth`, `offA12_orth`, count 48 |
| 0.72 without the prose projection | 0.7160 | `run_fixed_width_unprojected.py` | `data/fixed_width/curves.json`, `periodic4`, count 48 |
| 0.07 with the top 10 hex PCs ablated | 0.0695 | `run_fixed_width_unprojected.py` | `curves.json`, `hex_top10`, count 48 |
| Widths 30-80: 0.96 to 0.81 | 0.9584, 0.8111 | `run_fixed_width_other_widths.py` | `data/fixed_width/curves_widths.json`, `clean` and `periodic4_perp`, rel 0 |

Conditions that are in the saved files and not quoted in the post include: random subspaces inside the
top-50 token PCs (`tokpc12_0`, `tokpc12_1`: 0.087 and 0.095 at count 48), the isotropic random plane
(`iso2_0`: 0.988), and the single-frequency planes.

## Data

Committed:

- `data/fixed_width/curves_orth_prose.json` (`run_fixed_width.py`), `curves.json`
  (`run_fixed_width_unprojected.py`), `curves_widths.json` (`run_fixed_width_other_widths.py`).
- `data/variable_width/summary.json` and `summary_factor{7,9,10}.json` (`run_variable_width.py`). All four
  come from `--pc-pools 50 --pc-draws 10 --pc-docs 1600` (with `--factor 7`, `9`, `10` for the factor files) and also hold, per condition, the loss on the newline
  where one came (nats per newline) and on the hex token that came next (nats per character), and
  under `tokpc` the share of the tokens' second moment around the hex centroid mean in each subspace
  (`activation_share`), the share of the covariance in the top 50 raw PCs, and how much of the
  offset between the tokens' mean and the hex centroid mean each subspace contains.
- `data/gemma-2-9b-variable-width.json`, `data/gemma-2-9b-variable-width-factors.json`,
  `data/gemma-2-9b-width48.json`: the data inlined in the three figures, written by the `fig_*.py`
  scripts.
- `widgets/*.js`: the chart code the `fig_*.py` scripts inline into the HTML.

Reproducing: every ablation in `run_variable_width.py` depends on the hex and prose centroid files (the planes,
the prose PCs and the centering point come from them). The committed data were made with one copy of these
files; the data committed before (2026-11-30) came from another copy that differs slightly. Between the two, the
mean P(newline) by count of the plane ablations differed by up to 1% (relative) and the log-odds rises by at most
0.005, while nothing ablated, which does not use the centroids, was identical. A fresh harvest of the centroids
may differ by similar amounts.

Not committed (`*.npz`), regenerate with the commands above:

- `data/variable_width/results.npz` and `results_factor{7,9,10}.npz` (30-43 MB each), from the
  commands above. One record
  per non-newline token: `doc`, `line` (1-based), `count`, `width`, `newline_next`,
  `next_token_length`, and per condition `p_<condition>` (probability of a newline next) and
  `logp_<condition>` (log-probability of the token that came next), float32, for `clean`,
  `periodic4_perp`, `period8_perp`, `period4_perp`, `random4_perp` and `rawpc4_top50_s0` to `_s9`.
- The two centroid files in `hex_periodic/data/` (39 MB) and `prose_character_count/data/` (182 MB).

Forward passes in bfloat16 on a GPU are not guaranteed to be bit-reproducible across hardware and
library versions, so a new run can differ from the committed files in the last digits.
