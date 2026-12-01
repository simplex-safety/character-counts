# tracing_steering

Linear probes, a decomposition of centroid variance and steering experiments on Gemma-2-9B, for the
appendix "Tracing and steering c, r, and w". The probes ask at which layers the character count c,
the line width w and the characters remaining on the line r = w − c can be read out linearly. The
variance decomposition asks how much of the variance among the (w, c) cell centroids lies between
groups of equal c, w, r or w + c, against three nulls. The steering experiments add width-conditioned
count states, the width-agnostic count centroid or a counterfactual width to the residual stream and
measure the model's probability of a newline. The code calls the width k; the figures write w.

The probe, variance and steering experiments (including the width injection at newline tokens) are
Marmik Chaudhari's. Kyle Ray revised them: the exact count-preserving and remaining-preserving nulls
of the variance figure, the norm-matched random control of the steering figures, and the masking of
attention to newline tokens.

The 256 prose passages that every experiment reads (`data/english.txt`) are not in this repository,
so as it stands only the `fig_*.py` scripts run (see "Data").

All commands are run from the repository root.

## Figures

| Blog figure file (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `probe_r2_by_layer.png` (and `.pdf`) | Held-out R² of ridge probes at layers 0-41 for c, for w, for r on tokens with r < 40, and for r on all tokens | `uv run tracing_steering/fig_probe_r2.py` | CPU, a few seconds | `data/probe_r2_by_layer.json`. The pipeline that wrote it is only partly in this repository ("Linear probes" below). |
| `variance_explained_by_layer.png` (and `.pdf`) | For four groupings of the (w, c) cell centroids (c, w, r, and w + c as a sanity variable), the share of their variance that lies between group means, by layer, against the 99th percentiles of a permutation null, a count-preserving null and a remaining-preserving null | 1. `uv run tracing_steering/build_cell_documents.py`<br>2. `uv run tracing_steering/harvest_cells.py --gpu 0`<br>3. `uv run tracing_steering/permutation_null.py --gpu 0`<br>4. `uv run tracing_steering/harvest_token_nulls.py --gpu 0`<br>5. `uv run tracing_steering/harvest_token_nulls.py --gpu 0 --pool rem`<br>6. `uv run tracing_steering/export_variance_figure_data.py`<br>7. `uv run tracing_steering/fig_variance_explained.py` | 1: CPU. 2: one GPU, about 2 minutes; keeps 28.5 GB of float64 accumulators on the GPU and writes 14 GB. 3: one GPU, runtime not recorded. 4: one GPU, about 30 minutes. 5: one GPU, about 20 minutes. Steps 4 and 5 hold 69 GB of activations on the GPU ("Variance decomposition" below). 6, 7: CPU, seconds. | `google/gemma-2-9b`, `data/english.txt` (not in this repository) |
| `count_steer_width_agnostic.png` (and `.pdf`) | P(newline) at a mid-line read token of width-90 documents against the injected count c*, after adding at layers 10-14 the width-conditioned count state μ(c* \| w*) for w* = 60, 90, 120, the width-agnostic centroid μ̄(c*), or a random direction of the same norm. Dashed: documents read at their true width. | 1. `uv run tracing_steering/harvest_width_count_means.py --gpu 0`<br>2. `uv run tracing_steering/run_count_steering.py --gpu 0 --mask-scope all --mask-layers none --tag none`<br>3. `uv run tracing_steering/run_count_steering.py --gpu 0 --mask-scope all --tag none --only-random-nm`<br>4. `uv run tracing_steering/export_steering_figure_data.py`<br>5. `uv run tracing_steering/fig_steering_width_agnostic.py` | 1: one GPU, about 2 minutes. 2, 3: one GPU; the script does not record its runtime (in the original runs, successive variants finished about 30 minutes apart). 4, 5: CPU, seconds. | `google/gemma-2-9b`, `data/english.txt` |
| `count_steer_remaining_exact_none_vs_rd_all.png` (and `.pdf`) | The width-conditioned injections for w* = 30, 60, 90, 120 against the characters remaining on the injected line, r* = w* − c*: unmasked (left), and with the read token unable to attend to any newline token at any layer (right) | Steps 1 and 2 of the row above, then<br>`uv run tracing_steering/run_count_steering.py --gpu 0 --mask-scope read --mask-layers 0-41 --tag rd_all`<br>`uv run tracing_steering/export_steering_figure_data.py`<br>`uv run tracing_steering/fig_steering_masked.py` | As in the row above | `google/gemma-2-9b`, `data/english.txt` |
| `newline_width_injection.png` (and `.pdf`) | P(newline) at word-end tokens of 256 width-90 documents against the true count c, when the difference of two width centroids, g(w*) − g(90), is added at the newline tokens, for w* = 50, 60, 70, 80, 120: at layer 13 alone (left) and at layers 10-14 (right) | `uv run tracing_steering/fig_newline_width_injection.py` | CPU, a few seconds | `data/newline_width_injection.json`, exported from a sweep that is not in this repository ("Width injection at newline tokens" below) |

`export_steering_figure_data.py` exports every variant it finds under `data/results/`; after the
commands above, that is `none` and `rd_all`. The committed JSON holds 13 variants (listed under
"Count steering"), and `fig_steering_masked.py --right <variant>` draws any of them against the
unmasked run. `--treat all` (both steering figure scripts) uses all 288 reads instead of the 63 whose
next word has 5 characters.

The JSON files keep the ±1 s.d. bands of the original interactive figures (a few thousandths wide for
the probes and the variance decomposition). The figures leave them out; `PAPER_BANDS=1` draws them.

The figures are set in STIX, which ships with matplotlib, so no font has to be installed. How the
files in `figures/` compare with the post's:

- `variance_explained_by_layer.png` is saved at 220 dpi, the resolution of the post's file (the others
  at 300 dpi). It is pixel-identical to the post's file when drawn with matplotlib's default backend
  on macOS. With the Agg backend (the default without a display, for example on a Linux server) the
  tight layout comes out one pixel narrower, 1405 instead of 1406 pixels wide.
- `count_steer_width_agnostic.png`, `count_steer_remaining_exact_none_vs_rd_all.png` and
  `newline_width_injection.png` match the post's files by eye. The post's files were rendered from the
  PDFs, so their sizes differ by 1-2 pixels.
- `probe_r2_by_layer.png` draws the same numbers in the same layout, but the post's file is an earlier
  rendering in a sans-serif face. The script uses the serif style of the other four figures.
- All five PDFs are identical, apart from the creation date, to those written by the scripts the
  post's figures were made with.

## Setup as implemented

### Model, documents and layers

- Model: `google/gemma-2-9b`, loaded with `AutoModelForCausalLM.from_pretrained(...,
  torch_dtype=torch.bfloat16)` on the GPU given by `--gpu` (`load_model_generic` in
  `harvest_width_count_means.py`), by hub name with no pinned revision. Attention uses the library
  default (sdpa); `run_count_steering.py --attn-impl` changes it.
- Corpus: `data/english.txt`, 256 English prose passages written by a language model, about 1,350
  characters each, stored as blocks of a line `EXAMPLE 0001`, the passage, and a blank line (read by
  `common.read_examples`).
- Wrapping: a document is one passage greedily word-wrapped at width k (`common.wrap_word`).
  Whitespace is collapsed, each line takes words while its length stays at most k, and a word longer
  than k gets a line of its own. Lines are joined with `"\n"`, with no trailing newline.
- Documents are run in batches, 16 per forward pass (8 for the unmasked reference curves of the
  steering experiment), right-padded, with an attention mask, and tokenized with the tokenizer's
  defaults, so a BOS token is prepended. The steering scripts truncate documents at 512 tokens; the
  probe and variance harvests do not truncate.
- Newline tokens, for the P(newline) readouts and the attention masks, are all vocabulary tokens whose
  decoded text starts with `"\n"` (`patch_common.break_token_ids`). P(newline) at a position is the
  softmax of that position's logits over the vocabulary, in float32, summed over these tokens.
- Layers: "layer l" is the output of decoder block l, l = 0, ..., 41, taken from `hidden_states[l + 1]`
  or with a forward hook on block l. In the transformers version of `uv.lock` (5.5.0) the last entry
  of `hidden_states` is the output of the final RMSNorm, so layer 41 in the probe and variance figures
  is the normalised stream. `harvest_cells.py` also saves the raw output of block 41
  (`sums_rawlast.npy`); with it, the last point of the variance figure moves from 0.133 to 0.114
  (count) and from 0.837 to 0.846 (remaining). The steering patches are at layers 10-14 and are not
  affected.
- The data of the variance and steering figures come from Kyle Ray's reruns with transformers 5.5.0
  and torch 2.10.0, the versions in `uv.lock`. The probe and injection data come from Marmik
  Chaudhari's runs, whose package versions are not recorded. The unmasked steering rerun reproduces
  the curves of the original run, except that the width-agnostic arm peaks at 0.457 instead of 0.475.

### Two character-count conventions

- Probes and variance decomposition: a token's count c is the number of characters from the last
  newline through the end of the token (`harvest_probe_activations.token_labels`, from the tokenizer's
  offset mapping), as elsewhere in this repository. A token is labelled if it contains no newline, a
  newline precedes it (it is on line 2 or later) and c ≤ k.
- Steering (the means μ(c | w), the read tokens, the reference curves and the injected count c*): c is
  the number of characters on the line before the token's first character
  (`common.char_counts_from_offsets`). Tokens on lines 1-3 (up to and including the third newline),
  tokens that start with a newline and counts above 160 are left out.

### Linear probes (`probe_r2_by_layer`)

This repository has the activation harvest (`harvest_probe_activations.py`) and the figure script,
but not the script that builds the 768 probe documents (`data/docs.jsonl`), the script that fits the
probes, or the export of the figure's JSON. What is recorded about them, in `config.py` and the notes
of the original pipeline:

- Documents: each passage wrapped at three widths, one drawn from each of the bands 20-63, 64-107 and
  108-150, giving 768 documents with about 222,000 labelled tokens. The drawn widths and their seed are
  not recorded.
- Targets: c; k; r = k − c on tokens with r < 40 (`R_MAX`); and r on all tokens (drawn as
  "w − c < 150", which every token satisfies since k ≤ 150).
- Activations: `harvest_probe_activations.py --model gemma --gpu 0` writes all 43 entries of
  `hidden_states` (the embedding output and the 42 block outputs) at every labelled token to a float16
  memmap, about 68 GB for 222,000 tokens.
- Probes: ridge regression on the raw residual stream in float64, with each dimension standardised by
  the training statistics and the target centred (an unpenalised intercept). The ridge α is chosen
  from 15 values log-spaced from 0.1 to 10^6 on a validation split of 20% of the training passages;
  the probe is then refit on the whole training half and scored as R² on the held-out half. There are
  5 independent 50/50 train/test splits by passage, so a passage wrapped at another width never
  appears on the other side. The lines are means over the splits; the bands (not drawn) are ±1 s.d.
- Layers: the figure script of the original pipeline drops the first entry (the embedding output), so
  layer l is `hidden_states[l + 1]` and layer 41 is the final-norm output.
- Peaks in the committed data: c 0.958 at layer 11, w 0.902 at layer 10, r (r < 40) 0.880 at layer 12.

### Variance decomposition (`variance_explained_by_layer`)

- Documents (`build_cell_documents.py`): every passage wrapped at every width k = 15, 20, ..., 150
  (28 widths), 7,168 documents.
- Tokens and cells: labels as for the probes. Each labelled token falls in the cell (k, c),
  c = 1, ..., k: 2,310 cells and 2,064,920 tokens.
- Passage groups: the passages are split into 10 groups
  (`np.random.default_rng([20260810, 424242]).permutation(256) % 10`). `harvest_cells.py` sums the
  activations of each cell separately for each group, at all 43 entries of `hidden_states` and at the
  raw output of block 41, in float64 on the GPU, and saves the sums as float32. `collect_cells.py` is
  the original version of this pass, without the sums of squared norms and the raw block-41 sums.
- Half-samples: 5 halves, each the union of 5 groups (`np.random.default_rng([20260810, 991,
  h]).permutation(10)[:5]` for h = 0, ..., 4).
- Kept cells: 0 ≤ k − c < 40 (1,045 cells) and at least 100 tokens in each of the 5 halves, which
  leaves 1,044 cells holding 1,209,894 tokens.
- Statistic: for each layer, grouping and half, the cell means m_i are centred on their token-weighted
  mean. The total is Σ_i n_i ‖m_i‖², with n_i the tokens of cell i in the half. The between-group part
  is Σ_g N_g ‖m̄_g‖², with m̄_g the token-weighted mean of the cells in group g and N_g their tokens.
  The figure plots between / total, computed in the full 3,584-dimensional space. It is a share of the
  variance among the cell centroids, not of the token-level variance. The groupings are c, k, k − c
  and k + c.
- Permutation null (`permutation_null.py`): the grouping's labels are permuted over the kept cells,
  each cell's mean and weight moving together; 1,000 draws per layer, grouping and half; the 99th
  percentile.
- Count-preserving null (`harvest_token_nulls.py`): in each half, the tokens of all kept cells with the
  same c are pooled and dealt back to those cells at random, each cell keeping its number of tokens.
  The between-group sum of squares of the reassigned cell means is divided by the observed total;
  1,000 draws per layer and half; the 99th percentile. For the count grouping it equals the observed
  value, so it is not drawn on the count panel.
- Remaining-preserving null (`harvest_token_nulls.py --pool rem`): the same with the tokens pooled by
  k − c; not drawn on the remaining panel.
- `harvest_token_nulls.py` captures 8 layers per forward pass and keeps them for all 1,209,894 tokens on
  the GPU in bfloat16, 69 GB next to the model; with less GPU memory, lower `STREAMS_PER_PASS` at the
  top of the script. Its observed cell sums agree with those of `harvest_cells.py` to 2e-7 (relative;
  saved in its output as `check_sum`).
- The curves are means over the 5 halves. The observed curve's ±1 s.d. over halves is in the JSON but
  not drawn.
- `variance_by_grouping.py` is the original statistic (Marmik Chaudhari's): the same documents,
  cells, halves and permutation null, but computed in a rank-384 basis of the cell means (98.8-99.8% of
  their variance; values within 0.01 of the full space), and with a count-preserving null that gives
  each cell the mean of a randomly chosen other cell with the same count (drawn with replacement)
  while the cell keeps its own weight. The resampling inflates that null: on the count panel, where a
  count-preserving null should equal the observed curve, it reaches 0.289 at layer 41 against an
  observed 0.133. The figure uses the token-level nulls above.
  `uv run tracing_steering/variance_by_grouping.py --model gemma --gpu 0` recomputes the original
  numbers from the cell sums (runtime not recorded).

### Count steering (`count_steer_width_agnostic`, `count_steer_remaining_exact_none_vs_rd_all`)

- Width-conditioned means μ(c | w) (`harvest_width_count_means.py`): every passage wrapped at
  w = 20, 30, ..., 150. For each w and count c, the output of blocks 0-20 is averaged over the tokens
  with that count (start-of-token convention above), accumulated in float32.
- Sheet subspace, at each patched layer l = 10, ..., 14 (`blog_count_steer.load_geometry`): the top 8
  right singular vectors U_l of the centred stack of μ(c | w) for w = 20, 30, ..., 130 and 3 ≤ c < w.
- Width-agnostic centroid μ̄(c): the token-weighted mean of μ(c | w) over w = 20, 30, ..., 150, for
  c ≥ 3.
- Recipient documents: the passages shuffled with `np.random.default_rng(42)`; the first 96, wrapped
  at width 90.
- Read tokens (`boundary_steer.build_read_batches`): on each of lines 4, 5 and 6, the token whose count
  is closest to 40 (`max(8, round(0.45 * 90))`), among tokens that are the last of 3 consecutive
  labelled tokens with increasing counts and that have a later token that is not a newline token. One
  read per line gives 288 reads, each in its own copy of the document. ℓ is the length in characters
  of the next token that is not a newline token (the next word). The figures use the 63 reads with
  ℓ = 5; `--treat all` uses all 288.
- Patch (`blog_count_steer.eval_arm_add`): at each of layers 10-14, a vector is added to the block's
  output at the read token and the two tokens before it, h ← h + α U_l U_lᵀ (μ_arm(c_target) −
  μ_ref(c_true)), with α = 1. The read token's target is the injected count c*, and the two earlier
  tokens keep their count differences from it. μ_ref is μ(c | 90) for the width-conditioned arms and
  μ̄ for the others. Positions without a mean are not patched, and a read whose own token has no mean
  is dropped. c* = 3, 6, ..., 129 and 130.
- Width-conditioned arms: w* = 30, 40, ..., 120, with targets μ(c* | w*). Counts c* ≥ w*, which a
  width-w* line never reaches, are not evaluated.
- Width-agnostic arm: targets μ̄(c*), the intervention of Gurnee et al.
- Random control: one fixed random unit direction per layer (`torch.Generator().manual_seed(42 +
  7919 * l)`), scaled at every patched token to the norm of the width-agnostic patch there
  (`run_count_steering.py --only-random-nm`, run for `none` only). The original control (`random` in
  the JSON, not drawn) sends the width-agnostic targets through a random rank-8 subspace, which keeps
  only 2-4% of the patch's length.
- Readout: P(newline) at the read token. The curves are means over the reads at each c*. The clean
  model gives P = 0.008 on the 63 reads (0.007 on all 288).
- Masks (`run_count_steering.NewlineAttentionMasker`): a forward pre-hook on the self-attention of each
  masked layer edits its attention mask. With `--mask-scope read` only the query at the read token is
  blocked from every earlier newline token, and all other tokens attend as usual; in a causal model
  this is the same as processing the context normally and masking only the read step. With
  `--mask-scope all` every query is blocked from earlier newline tokens (a token still attends to
  itself). The masked panel in the post is `rd_all`, the read scope at all 42 layers.
- Reference curves (`blog_count_steer.collect_refs`): the clean P(newline) at every word-end token on
  lines 4 and later of the same 96 passages wrapped at w = 60, 90 and 120, binned by count in bins of
  3 (bins with at least 10 reads), restricted to ℓ = 5 for the 63-read figures. Under a read-scope
  mask they come from one read per document copy on lines 4-6
  (`run_count_steering.collect_refs_single_read`), as for the steered reads. The width-agnostic figure
  draws the unmasked curves over their last 32 characters.

The variants in `data/count_steer_remaining_masked.json` (pass the variant as `--tag`):

| Variant | `run_count_steering.py` flags | Attention to newline tokens removed |
|---|---|---|
| `none` | `--mask-scope all --mask-layers none` (then `--only-random-nm`) | none |
| `rd_all` | `--mask-scope read --mask-layers 0-41` | the read token's, at all layers |
| `rd_ge1`, `rd_ge5`, `rd_ge10`, `rd_ge15`, `rd_ge20`, `rd_ge30` | `--mask-scope read --mask-layers 1-41` (`5-41`, ..., `30-41`) | the read token's, from layer 1, 5, 10, 15, 20 or 30 on |
| `rd_ge10_last` | `--mask-scope read --mask-layers 10-41 --mask-newlines last` | the read token's to the most recent newline only, layers 10-41 |
| `rd_ge10_older` | `--mask-scope read --mask-layers 10-41 --mask-newlines older` | the read token's to every newline but the most recent, layers 10-41 |
| `gl_ge10`, `gl_ge15` | `--mask-scope all --mask-layers 10-41` (`15-41`) | every token's, from layer 10 or 15 on |
| `all` | `--mask-scope all --mask-layers 0-41` | every token's, at all layers |

`blog_count_steer.py` (the original steering run, with arms w* = 60, 90, 120) and `boundary_steer.py`
are Marmik Chaudhari's modules, which `run_count_steering.py` imports; `run_count_steering.py`
without a mask reproduces `blog_count_steer.py`'s run. The entry point of `boundary_steer.py` is a
different experiment (Qwen3-8B-Base, several languages) and is not set up for this repository.

### Width injection at newline tokens (`newline_width_injection`)

The sweep behind this figure is Marmik Chaudhari's and is not in this repository.
`export_injection_figure_data.py` builds the committed JSON from its outputs, placed under
`data/results/width_steer/`: `rows_L13.npz`, `rows_L10-14.npz` and `meta.json` of a run on 256
documents, and `positions.json` of a token-scope run on 96 documents. What is recorded:

- Documents: passages wrapped at width 90.
- Width centroids: g_l(w) is the mean output of block l at the newline tokens after the first three
  lines of documents wrapped at w. The width subspace is spanned by the top 4 right singular vectors
  of the centred g_l(w), w = 20, 25, ..., 150 in the sweep's shared code.
- Intervention: g_l(w*) − g_l(90), projected onto the width subspace, is added (α = 1) at the newline
  tokens, at layer 13 alone or at each of layers 10-14; w* = 30, 40, ..., 130 (the figure draws 50,
  60, 70, 80 and 120).
- Readout: P(newline) at every word-end token, 53,576 reads per layer set, binned by the true count c
  in bins of 3 (bins with at least 10 reads). The sweep's shared code counts c through the end of the
  token. Which lines are read is not recorded for this run.
- Token scopes (in the JSON, not drawn; 96 documents, layers 10-14). "Fire" is P(newline) on reads
  whose next word overflows the injected width 60 (within 12 characters), with w* = 60. "Veto" is
  P(newline) on reads whose next word overflows the true width 90, with w* = 120. Unpatched: fire
  0.009, veto 0.681. Patching every newline token: fire 0.297, veto 0.010. Only the newline tokens
  after line 3: 0.264 and 0.267. Only the first three newline tokens: 0.055 and 0.569. Only the
  content tokens: 0.018 and 0.023.

### Differences from the post's text

- The post says the probes leave out the first three lines; the probe labels leave out only the first
  line.
- The post restricts the variance decomposition to r ≤ 40; the code keeps the cells with r < 40.

## Data

Committed in `data/`:

| File | Written by | Contents |
|---|---|---|
| `probe_r2_by_layer.json` (13 KB) | the original probe pipeline (not in this repository) | The Plotly traces of the interactive probe figure: for each of the four probes, the mean held-out R² over 5 splits at layers 0-41 and its ±1 s.d. band |
| `variance_explained_by_layer_corrected.json` (26 KB) | `export_variance_figure_data.py` | For each grouping, at layers 0-41: the observed share (mean over the 5 halves, with its ±1 s.d. band) and the 99th percentiles of the three nulls |
| `count_steer_remaining_masked.json` (369 KB) | `export_steering_figure_data.py` | 13 mask variants. For each variant and read set (`exact`: ℓ = 5; `all`): the curve of every injected width against c* and r*, the width-agnostic and random arms, the clean value and the true-width reference curves |
| `newline_width_injection.json` (22 KB) | `export_injection_figure_data.py` | Binned P(newline) curves for w* = 30, 40, ..., 130 and the unpatched model, at layer 13 and at layers 10-14; the token-scope numbers |

Not committed (ignored by `tracing_steering/.gitignore` and the repository's `.gitignore`;
regenerate):

| File | Size | How to regenerate |
|---|---|---|
| `data/docs_cells.jsonl` | about 10 MB | `uv run tracing_steering/build_cell_documents.py` (CPU) |
| `data/cache/gemma-cells/`: `sums.npy`, `sums_rawlast.npy`, `sumsq.npy`, `sumsq_rawlast.npy`, `counts.npy`, `meta.json` | 14 GB (`sums.npy`), 331 MB (`sums_rawlast.npy`), the rest under 10 MB | `uv run tracing_steering/harvest_cells.py --gpu 0` (one GPU, about 2 minutes) |
| `data/cache/gemma-cells/results_cells.npz` and `.json` | small | `uv run tracing_steering/variance_by_grouping.py --model gemma --gpu 0` (optional: the original statistic) |
| `data/results/perm_null_full.npz`, `token_nulls.npz`, `token_nulls_rem.npz` | under 100 KB each | `permutation_null.py`, `harvest_token_nulls.py` and `harvest_token_nulls.py --pool rem` (commands in "Figures") |
| `data/cache/gemma-2-9b/width_count_means/english/W20.pt`, ..., `W150.pt` | 342 MB in total | `uv run tracing_steering/harvest_width_count_means.py --gpu 0` (one GPU, about 2 minutes) |
| `data/results/<variant>/`: `rows_L10-14.npz`, `refs_rows.npz`, `refs.json`, `steer_L10-14.json`, `meta.json` | about 30 MB for all 13 variants | `run_count_steering.py` with the flags above |
| `data/cache/gemma/`: `acts.mm`, `labels.npz`, `meta.json` | about 68 GB | `uv run tracing_steering/harvest_probe_activations.py --model gemma --gpu 0` (needs `data/docs.jsonl`) |

Not in this repository:

- `data/english.txt`, the 256 passages that every experiment reads. No harvest or run script runs
  without it.
- `data/docs.jsonl` and the script that builds it, the probe fitter, and the export of
  `probe_r2_by_layer.json`.
- The width-injection sweep and its outputs.

The other modules: `config.py` (constants of the probe and variance pipelines), `common.py`
(wrapping, count labels, corpus reading), `patch_common.py` (patching hooks, newline tokens) and
`figure_style.py` (the figures' style). `collect_cells.py`, `variance_by_grouping.py`,
`blog_count_steer.py` and `boundary_steer.py` are the original passes, kept because the other scripts
import them or to reproduce the original numbers. `harvest_probe_activations.py`,
`collect_cells.py`, `harvest_cells.py` and `variance_by_grouping.py` also take `--model qwen`
(Qwen3-8B-Base), which the post does not show; `permutation_null.py` and `harvest_token_nulls.py`
are for Gemma-2-9B only.
