# linewrap_theory

A synthetic line-wrapping task, the predictive states an optimal predictor of it must track, small
transformers trained on it, and the comparison of those states with the (c, w) centroids of the toy
transformer and of Gemma-2-9B. This is the code for the section "A theoretical account of the count x
width sheet" and its appendix, "Technical details of the predictive-generator analysis and toy models
of the count x width manifold".

There are four parts: the exact theory (the predictive-state machine of the process, its forecasts and
forecast embeddings, and the minimal dimension of a linear model of it), the toy (training, the
checkpoint, and its activations), the Gemma-2-9B harvests, and the figures, which are built from JSON
payloads that one script (`make_figure_data.py`) computes from the theory and the activations.

## Figures

All commands are run from the repository root. This directory has its own Python environment
(see "Environment"): commands that use it start with `uv run --project linewrap_theory`; the Gemma-2-9B
harvests use the repository's root environment and start with `uv run`. Runtimes are for an Apple M-series
laptop unless a GPU is named.

| Blog figure (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `line-wrap-generator.html` (figure 21) | The synthetic line-wrapping process: tokens of c_k characters fill a line until the next one would exceed the width w; then a newline is emitted and that token starts the next line. Play steps through generation; New samples a fresh width and sequence. | none: a hand-written page | - | - |
| `toy_chart_steps_free_explore.html` (figure 22) | The predictive states (c, L, U) against the toy's layer 1 activations, in five steps: raw activations, colored by the latest token's length, (c, L, U) centroids, colored by lines seen, (c, w) centroids; and a Free explore mode. | `uv run --project linewrap_theory linewrap_theory/harvest_toy_centroids.py`<br>`uv run --project linewrap_theory linewrap_theory/make_figure_data.py`<br>`uv run --project linewrap_theory linewrap_theory/fig_toy_steps.py` | Harvest: 1.5 min (Apple GPU; a CPU also works). Data: 1 s. Figure: 1 s. | `data/toy_chart_steps.html` (the step figure, with `data/data_toy_chart.json`'s numbers inlined; see "Data") |
| `final_gemma_frames.html` (figure 23) | Gemma-2-9B layer 10 (c, w) centroids and a sample of raw activations, in the top three PCs of the raw activations and in the top three PCs of the centroids. | `uv run linewrap_theory/make_gemma_corpus.py --docs-per-width 2000 --lines-per-doc 8`<br>`uv run linewrap_theory/harvest_gemma_cw.py --shard 0 --docs-per-width 1000 --layers 10 --conds eric2` (and `--shard 1`)<br>`uv run linewrap_theory/harvest_gemma_raw.py --layer 10`<br>`uv run linewrap_theory/prep_gemma_frames.py 10`<br>`uv run --project linewrap_theory linewrap_theory/extract_gemma_frames.py`<br>`uv run --project linewrap_theory linewrap_theory/make_figure_data.py`<br>`uv run --project linewrap_theory linewrap_theory/fig_gemma_frames.py` | Harvests: one GPU with Gemma-2-9B (GPU time not recorded). The rest: CPU, seconds. | `data/data_gemma_frames.json` (committed) |
| `final_forecast_steps.html` (figure 24) | The coordinate embedding and the forecast embedding of the toy task's (c, w) states, in five steps: the next-newline embedding by characters remaining; three lines of constant r, each a single point; one line of text; the all-newline embedding; the same colored by line progress (c/w) and width (hovering lights the states with the same r). Free explore: either embedding vector, any horizon D, either coloring. | `uv run --project linewrap_theory linewrap_theory/make_forecast_embeddings.py big --skip-lines 3`<br>`uv run --project linewrap_theory linewrap_theory/make_figure_data.py`<br>`uv run --project linewrap_theory linewrap_theory/fig_forecast_steps.py` | CPU, 40 s, then 1 s and 1 s. | `data/data_forecast.json` (committed) |
| `final_theory_layers_steps.html` (figure 25) | Theory against the (c, w) centroids at an earlier and a later layer of the toy (layers 1 and 2) and of Gemma-2-9B (layers 10 and 15), and the toy's layer 2 fitted onto Gemma's layer 15; Free explore shows each model's earlier and later layers side by side with a Theory / Activations switch. | `uv run --project linewrap_theory linewrap_theory/harvest_toy_centroids.py`<br>`uv run --project linewrap_theory linewrap_theory/make_theory_forecasts.py --skip-lines 3 --rebuild --no-table`<br>the Gemma-2-9B (c, w) centroid PCs (see "Data")<br>`uv run --project linewrap_theory linewrap_theory/make_figure_data.py`<br>`uv run --project linewrap_theory linewrap_theory/fig_theory_vs_centroids.py` | Harvest: 1.5 min. Theory: CPU, 2 min, 1 GB of RAM. Data and figure: 1 s each. | `data/data_theory_layers.json`, `data/data_theory_layers_steps.json` (committed) |
| Table in "Minimal linear dimension of the line-wrap process" | HMM states and Hankel rank of single-width line-wrap machines and of mixtures over widths. | `uv run --project linewrap_theory linewrap_theory/hankel_rank.py` (`--check-mixture 20 40 [--gemma]` computes one mixture's rank directly)<br>`uv run --project linewrap_theory linewrap_theory/hankel_rank_exact.py --widths 20 150 --lengths gemma` (and `--lengths 2-8`): the exact check of the 20-150 mixtures | CPU, 2 min. The exact check: 46 min (lengths 1-15) and 31 min (lengths 2-8) on a 16-CPU server, 7 GB of memory. | `data/wc_empirical_plen.json` |

With the committed data, the four `fig_*.py` scripts run without a GPU and without the large arrays,
and reproduce the files in `figures/` byte for byte.

The step figure of figure 22 (`data/toy_chart_steps.html`) was built by Adam Shai on the page shell of
`final_widgets.py` with the numbers of `data/data_toy_chart.json`; `fig_toy_steps.py` adds the Free
explore button and controls to it. The other HTML figures are written whole by their scripts: the page
shell in `final_widgets.py`, the plotting kit `widgets/pgviz.js` (three.js r128), the progress x width
colormap `widgets/eric_color.js`, the page's script and its data, all inlined. The pages load three.js
from a CDN when opened.

## Environment

This directory is its own uv project (`pyproject.toml`, `uv.lock`, Python 3.12), separate from the
repository's root project, because the published files depend on the numerical library versions: with
the pinned versions every script here reproduces its published output byte for byte, and with NumPy 1.x
some principal axes come out mirrored. `uv run --project linewrap_theory ...` creates the environment on
first use.

- Training the toy needs the `train` extra: the Simplex training library `simplexity` (from GitHub, at
  the pinned commit), JAX, Hydra and MLflow. `uv run --project linewrap_theory --extra train ...`.
- The Gemma-2-9B harvests (`make_gemma_corpus.py`, `harvest_gemma_cw.py`, `harvest_gemma_raw.py`,
  `prep_gemma_frames.py`) use the repository's root environment, like the other Gemma experiments, and
  need a GPU and access to `google/gemma-2-9b`.

## Setup as implemented

### The process

- **Generator.** `training/matrices.py`, `linewrap`; sampled by `training/linewrap_sampler.py`. For one
  width w and content tokens with c_k characters, the machine has w + 1 position states S_0..S_w and one
  buffer state B_k per token. From S_i the token k is drawn with probability p_k; if i + c_k <= w it is
  emitted and the machine moves to S_{i + c_k}, otherwise a newline is emitted and the machine parks in
  B_k, which then emits token k and moves to S_{c_k}. A document starts from its machine's stationary
  distribution, so S_0 is never reached.
- **The toy task.** Token lengths 2-8, each with probability 1/7; widths 20-150, one width per
  document, drawn uniformly over the 131 widths. Vocabulary of 9: the seven content tokens (ids 0-6), the
  newline (7) and BOS (8). Documents of 511 tokens after BOS (a 512-token context).
- **Gemma-2-9B's version of the task** (its theory only): token lengths 1-15 at the frequencies of
  `data/wc_empirical_plen.json` (the word-length distribution behind the 1-15-character toys, standing in
  for Gemma-2-9B's tokenization of the Gutenberg corpus), widths 20-150.

### The theory

- **Predictive states.** `mss_core.py`, `LinewrapMSS`: the exact predictive-state machine of the
  mixture, with states (c, L, U, pending), where [L, U] is the interval of widths still consistent with
  the lines seen and "pending" marks the first chunk of a new line. 85,927 states for the toy task and
  154,286 for Gemma-2-9B's version.
- **(c, w) states.** A forecast of a (c, w) state is the occupancy-weighted mean of the forecasts of the
  predictive states at count c and true width w (exact, since forecasts are linear in the belief). The
  occupancy is that of a 512-token context after the first `--skip-lines` lines; the published figures
  use 3.
- **Forecast vectors.** For a horizon D, the next-newline vector has as entry h the probability that the
  first newline comes exactly h tokens ahead; the all-newline vector has the probability that the token
  h ahead is a newline, whether or not it is the first. The forecast embedding at D is the mass-weighted
  PCA of the D-dimensional vectors.
- **Figure 24** (`make_forecast_embeddings.py big --skip-lines 3`): 11,004 (c, w) states, counts 2-150,
  widths 20-150. The next-newline embedding is computed at D = 1-16, 18, 20, 22, 24, 28, 32, 40, 48, 56,
  64, 75; the all-newline embedding at D = 1-16, 18, 20, 22, 24, 26, 28, 32, 36, 40, 44, 48, 56, 64, 72,
  80, 96, 112, 128. Every embedding is rotated onto the coordinate plane (weighted orthogonal Procrustes),
  so changes of D read smoothly; the steps use D = 32. The coordinate embedding is the plane (c, w).
- **Figure 25** (`make_theory_forecasts.py --skip-lines 3`): the all-newline schedule to D = 256 for both
  tasks, on the (c, w) states with c >= 10 and mass >= 1e-6 (9,956 states each). The figure uses D = 32
  and the theory's top three PCs. The coordinate target is the flat plane (c, w, 0) in characters.

### The toy model

- **Training** (`training/train_simple.py`). The resolved configuration of the run is
  `toy_model/4847f627/config.yaml`; it is `--config-name config_linewrap_w20_150_holdout` with
  `predictive_model=transformer_d8_h2_ctx512_4L_modern`. A TransformerLens `HookedTransformer` with 4
  layers, d_model 8, 2 heads of dimension 4, a gated GELU MLP of width 32, RMSNorm and rotary position
  embeddings, context 512. AdamW (learning rate 1e-3, betas 0.9 and 0.999, no weight decay) with a
  reduce-on-plateau schedule whose patience of 100,000 steps keeps the rate constant; 50,000 steps of
  256 freshly sampled documents; seed 0. The widths 45, 70, 95, 120 and 145 are held out of training.
  To train it again (the configuration logs to a remote MLflow server; `mlflow=local` logs to `./mlruns`
  instead; the runtime of the original run was not recorded):
  `uv run --project linewrap_theory --extra train linewrap_theory/training/train_simple.py --config-name config_linewrap_w20_150_holdout predictive_model=transformer_d8_h2_ctx512_4L_modern mlflow=local`
- **Checkpoint.** `toy_model/4847f627/`: the step-45,000 checkpoint (`weights.pt`, with `cfg.json` for
  TransformerLens), the process definition (`process.json`) and the evaluation recipe
  (`eval_docs.json`). "4847f627" is the run's name throughout. Training saves its checkpoints as state
  dicts among the run's MLflow artifacts (`models/<step>/model.pt`); `weights.pt` is the one of step
  45,000, and `cfg.json` is the model's `HookedTransformerConfig`.
- **Activations** (`harvest_toy_centroids.py`). 8 seeds (9501-9508) x 8,192 documents (65,536). The
  residual stream after blocks 1 and 2 (`blocks.1.hook_resid_post`, `blocks.2.hook_resid_post`; layers
  are counted from zero, as for Gemma-2-9B). Activation sums are kept for every (c, L, U) predictive
  state and every (c, w) pair, split by line band min(line index, 3) and by two halves of the seeds
  (even seeds and odd seeds). A uniform sample of about 100,000 raw activations (float16) is kept with
  its labels (c, w, L, U, line index and the Bayes-optimal probability of a newline).
- **Centroids in the figures.** The fourth line and later (band 3), counts above 10, and groups with at
  least 96 positions (`toy_chart_fits.py`: `WARM_C`, `MINC_BIN`). Figure 25 uses the toy's (c, w)
  centroids that also have a theory state, widths 20-150 and counts 10-150: 9,825 centroids.

### Gemma-2-9B

- **Model and hook point.** `google/gemma-2-9b` in `bfloat16`, each document one sequence with BOS
  first, in batches of 16 (right-padded, with an attention mask); layer L is the output of
  `model.model.layers[L]`. `harvest_gemma_cw.py` sums activations in float32; `harvest_gemma_raw.py`
  keeps them in float16.
- **Corpus** (`make_gemma_corpus.py`). The paragraphs of `agentlans/project-gutenberg-top100` (config
  `en`, split `train`) with more than 50 words, shuffled once (`random.seed(0)`). For each width W = 20..145
  the paragraphs are scanned in that order and the first 2,000 that have no word longer than W and wrap
  (`textwrap.wrap`, default options) to at least 8 lines are used, cut to their first 8 lines, each line
  followed by a newline. A paragraph can appear at many widths but at most once per width.
- **Positions.** From the second newline token on (lines 0 and 1 are skipped) and counts c >= 10, where
  c counts the characters since the last newline including the current token.
- **(c, w) centroids** (`harvest_gemma_cw.py`, condition `eric2`: the positions above). The documents
  of each width are split into two shards by index (even and odd), 1,000 per shard; the cells kept are
  those with at least 32 positions in each shard: 9,261 cells (c 10-145, w 20-145) and 24,124,751
  positions. Figure 25 reads the same cells, with the same counts, from `data/gemma2_9b_cw_L10.npz` and
  `data/gemma2_9b_cw_L15.npz`: the cells, their counts, the centroids' coordinates on their top 128
  count-weighted PCs (`X`), the full weighted spectrum (`evals`), the two halves projected on the same
  PCs, and the harvest's settings (`meta`). These come from a later rerun on the same documents and
  positions, with float64 sums; its script is not in this repository, so the two arrays are published
  (see "Data"). Its leading PCs agree with those of `harvest_gemma_cw.py`'s centroids: the largest
  principal angle between the two is 0.6° for the top three PCs at layer 10 and 1.1° for the top six at
  layer 15.
- **Figure 23's frames.** `harvest_gemma_raw.py` samples 60,000 raw activations at layer 10 from the
  first 60 documents per width under the same position rule; `prep_gemma_frames.py` puts the sample and
  the (c, w) centroids (cells with at least 32 positions in each shard) into the PCA frame of each set;
  `extract_gemma_frames.py` keeps layer 10's top three coordinates of both sets in both frames, the raw
  sample thinned to 15,000 points.

### Fits

Every fit whose R² a figure shows is a count-weighted similarity Procrustes map: a rotation (reflection
allowed), one uniform scale and a shift, from a layer's top six centroid PCs onto a three-number target;
R² is the share of the target's count-weighted variance that the map reproduces. Targets: the coordinate
plane (c, w, 0) for the earlier layers, the forecast embedding's top three PCs at D = 32 for the later
layers, and Gemma-2-9B's centroids as figure 25's step 4 shows them when the toy is fitted onto Gemma
(step 5 and Free explore). In figure 22 the targets are the (c, L, U) values of the predictive states,
with a (c, w) pair at (c, w, w), and the PCs are those of the (c, L, U) centroids. Figure 23's frames,
figure 24's horizons and figure 25's step-2 orientation are rotations used only to line pictures up.

### Minimal linear dimension

`hankel_rank.py` builds each single-width machine as above (stationary start) and computes the rank of
its Hankel matrix as the rank of the product of bases of its reachable and observable subspaces. The rank
is numerical; the script prints the ratio of the first dropped singular value to the last kept one, which
is at most about 1e-15 in every row. The rank of a mixture over widths is the sum of the single-width
ranks; `--check-mixture` computes a mixture's rank directly as one block-diagonal machine (for widths
20-40 both are 735, and 945 with `--gemma`). Rows with a range of widths are mixtures over those widths;
token lengths are drawn uniformly, except in the last row, which uses Gemma-2-9B's version of the task
(lengths 1-15 at the frequencies of `data/wc_empirical_plen.json`; uniform frequencies give the same ranks).

`hankel_rank_exact.py` checks the two 20-150 mixtures without the sum: it finds the reachable and
observable subspaces of the whole mixture machine by an exact Krylov search and takes the rank of the
product of their bases, all modulo the prime 524287 (a lower bound on the rank over the rationals). With
token lengths 1-15 it gives 13,100, which is also an upper bound: the mixture's Hankel matrix is a weighted
sum of the single-width ones, each of rank at most w + 15, its number of reachable states. So 13,100 is
exact. With token lengths 2-8 it gives 11,790, the value in the table.

| width | token lengths | HMM states | Hankel rank |
|---|---|---|---|
| 3 | 1, 2 | 6 | 5 |
| 20 | 1, 2, 3 | 24 | 23 |
| 150 | 2-8 | 158 | 155 |
| 20-150 | 2-8 | 12,183 | 11,790 |
| 20-240 | 2-8 | 30,498 | 29,835 |
| 20-150 | 1-15 | 13,231 | 13,100 |

## Data

Committed:

| File | Size | Written by |
|---|---|---|
| `data/data_toy_chart.json` | 1.25 MB | `make_figure_data.py` |
| `data/data_gemma_frames.json` | 0.48 MB | `make_figure_data.py` |
| `data/data_forecast.json` | 5.5 MB | `make_figure_data.py` |
| `data/data_theory_layers.json` | 0.82 MB | `make_figure_data.py` |
| `data/data_theory_layers_steps.json` | 0.17 MB | `make_figure_data.py` |
| `data/toy_chart_steps.html` | 1.96 MB | the step figure of figure 22 (see "Figures") |
| `data/wc_empirical_plen.json` | 1 KB | the token-length distribution of Gemma-2-9B's version of the task |
| `data/cache_hazard_wc.npz` | 0.50 MB | the theory's 11,004 (c, w) states with chart coordinates (c and the expected bounds of the width), which `toy_chart_fits.py` uses to match the toy's (c, w) centroids to theory states. Its script is not in this repository. |
| `toy_model/4847f627/weights.pt` | 1.1 MB | the toy checkpoint |

Not committed (`*.npz` is ignored by git); regenerate with the scripts:

| File | Size | Regenerate with |
|---|---|---|
| `data/cache_rawcent_4847f627.npz` | 39 MB | `harvest_toy_centroids.py` |
| `data/cache_mss_forecast_gt_skip3.npz` | 18 MB | `make_theory_forecasts.py --skip-lines 3 --rebuild --no-table` |
| `data/linewrap_blog_explorer_big_skip3.html` | 5.8 MB | `make_forecast_embeddings.py big --skip-lines 3` |
| `data/cache_gemma_l10_frames.npz` | 0.76 MB | the figure-23 chain (GPU), or the release below |
| `data/gemma2_9b_cw_L10.npz`, `data/gemma2_9b_cw_L15.npz` | 13 MB each | the release below |

The three Gemma-2-9B arrays (27 MB in all) are attached to the release `linewrap-theory-data-v1`, so the
figure data can be rebuilt without a GPU. From the repository root:

```
for f in gemma2_9b_cw_L10.npz gemma2_9b_cw_L15.npz cache_gemma_l10_frames.npz; do
  curl -L -o linewrap_theory/data/$f \
    https://github.com/simplex-safety/character-counts/releases/download/linewrap-theory-data-v1/$f
done
```

The release notes give each file's size and SHA-256.

## Reproducibility

With the pinned environment, and starting from the toy checkpoint, the theory and the three Gemma-2-9B
arrays, these steps reproduce the published files byte for byte: `harvest_toy_centroids.py`,
`make_theory_forecasts.py --skip-lines 3`, `make_forecast_embeddings.py big --skip-lines 3`,
`make_figure_data.py` (all five payloads) and the four `fig_*.py` scripts (all five figures, with the
hand-written figure 21). `hankel_rank.py` reproduces the appendix's table. The Gemma-2-9B harvests run in
`bfloat16` on a GPU and were not re-run for this repository.
