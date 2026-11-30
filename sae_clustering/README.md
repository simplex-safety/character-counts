# sae_clustering

Can unsupervised clustering of SAE latents recover the set of latents that tile the character
count manifold? These experiments build a graph over the 16,384 latents of the Gemma Scope SAE
at layer 11 of Gemma-2-9B (`gemma-scope-9b-pt-res`, `layer_11/width_16k/average_l0_118`), with
edge weights from decoder cosine similarity or from co-activation statistics over 1B tokens of
The Pile, run community detection across resolutions, and score each partition by the maximum
intersection over union (IoU) between a community and the reference set of 20 latents found in
`sae_tiling`. The best community is then used to visualize raw activations, and those point
clouds are compared with the same activations in the basis of the character count centroids.

All commands are run from the repository root.

## Figures

| Blog figure (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `leiden-core-3Medges-1000M-main.png` | Max IoU with the reference set against Leiden resolution, one line per edge weight (decoder cosine, PMI, NPMI, Jaccard, mean-field Ising), 3M-edge graphs. Line: mean over 3 seeds; band: min to max over seeds. | 1. `uv run sae_clustering/cooccurrence/run_shards.py --devices cuda:0 cuda:1 cuda:2 cuda:3`<br>2. `uv run sae_clustering/cooccurrence/merge.py`<br>3. `for m in ising pmi npmi jaccard cosine; do uv run sae_clustering/sweep.py --metric $m; done`<br>4. `uv run sae_clustering/fig_leiden_iou.py` | 1: 4 GPUs, 7.7 h each (see "Cost"). 2: CPU. 3: CPU, 48 workers, 35 to 67 min per weight. 4: CPU, seconds. | Reference set `sae_tiling/data/width_16k_l0_118_c10to150w160/gemma-2-9b-tiling.json` (`sae_tiling/tiling.py`) |
| `louvain-vs-manual-tuning-columns-gemma-2-9b-layer11-l0118.html` | Tuning curves p(latent fires \| character count) for the union of the best community and the reference set, grouped by membership (community only, both, reference only). | 5. `uv run sae_clustering/tiling_sets.py`<br>6. `uv run sae_clustering/fig_tuning_columns.py` | CPU. 5: about a minute (loads the SAE on CPU). 6: under a second. | `data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json` (step 3); `sae_tiling/data/width_16k_l0_118_c10to150w160/{gemma-2-9b-tiling.json, harvest.npz}`; `prose_character_count/data/gemma-2-9b-double-c10to150-w160.json` |
| `community-pointclouds-2x2-gemma-2-9b-layer11-l0118.html` | Raw layer-11 activations at tokens where community latents fire, on The Pile and on the synthetic prose corpus, as PCs 1-3 of (a) the projection onto the span of the community's decoder directions and (b) the reconstruction from the community's latents. | 7. `uv run sae_clustering/harvest_raw.py --corpus synthetic`<br>8. `uv run sae_clustering/harvest_raw.py --corpus pile`<br>9. `uv run sae_clustering/project_community.py`<br>10. `uv run sae_clustering/fig_pointclouds_2x2.py` | 7, 8: 1 GPU, about a minute each after model load. 9: CPU, 1 to 8 min. 10: CPU, a second. | Steps 3 and 5; the reference tiling run (JSON and `harvest.npz`); `prose_character_count/data/gemma-2-9b-double-c10to150-w160.json` |
| `centroid-pcs-raw-activations-gemma-2-9b-layer11.html` | Appendix. The same three directions in all panels (PCs 1-3 of the character count centroids, counts 10-150): the 141 centroids, 6,000 raw activations on synthetic prose, 6,000 raw activations on The Pile at tokens where a community latent fires. | 11. `uv run sae_clustering/fig_centroid_pcs_raw.py` | CPU, about 2 min. | Steps 7 and 8; `prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz` (`prose_character_count/harvest_centroids.py`) |

Steps 1 and 2 (the co-activation harvest) can be skipped by downloading the count matrix they
produce; see "Data" below.

Numbers quoted in the appendix that need further runs:

```
# pseudolikelihood couplings (alpha = 0.01, then alpha = 100 from the cached codes)
uv run sae_clustering/plm_ising.py --device cuda:0
uv run sae_clustering/plm_ising.py --alpha 100
uv run sae_clustering/sweep.py --metric plm --plm-j sae_clustering/data/plm/J_layer11_l0118_fit500k_alpha0.01.npz
uv run sae_clustering/sweep.py --metric plm --plm-j sae_clustering/data/plm/J_layer11_l0118_fit500k_alpha100.0.npz

# Louvain instead of Leiden (networkx), at four edge budgets
for m in ising pmi npmi jaccard cosine; do
  uv run sae_clustering/sweep.py --metric $m --algo louvain --edge-budgets 3000000 1000000 300000 100000
done
# and the two --metric plm commands above with the same two extra flags
```

The 100k edge budget needs no extra run: every Leiden sweep file holds both budgets
(`sweep.py` defaults to `--edge-budgets 3000000 100000`), and
`uv run sae_clustering/fig_leiden_iou.py --budget 100000` plots it.

`sweep.py` with no arguments is `--metric ising --algo leiden --ckpt 1000M
--ref-run width_16k_l0_118_c10to150w160 --out-tag _c10to150w160ref --edge-budgets 3000000 100000`.

### Cost

| Step | Cost as measured |
|---|---|
| `cooccurrence/run_shards.py` | 4 GPUs, 7.69 h each, about 9,000 tokens/s per GPU. This was a run that accumulated 22 SAEs (layers 8 to 18) in the same pass, with the model truncated to 19 blocks. The default here is the one SAE the figures use, with the model truncated to 12 blocks; that run does less work per token and was not timed separately. Each SAE needs a 16,384 x 16,384 int32 accumulator (1.07 GB) on the GPU. |
| `sweep.py`, Leiden | With 48 workers, the 363 runs (121 resolutions x 3 seeds) at 3M edges took 1,948 s (NPMI), 2,241 s (cosine), 2,451 s (PMI), 3,768 s (mean-field Ising) and 3,886 s (Jaccard) wall time, and 101 to 199 s at 100k edges. Summed over runs, the mean-field Ising sweep at 3M edges is 51 CPU-hours. Pseudolikelihood: 2,095 s (alpha 0.01) and 1,083 s (alpha 100, 886k edges). |
| `sweep.py`, Louvain | Summed over runs, about 7 CPU-hours per co-activation or cosine weight at 3M edges and 11 CPU-hours for all four budgets. |
| `plm_ising.py` | Harvest of 2M tokens: under a minute on one GPU after model load. Fit on 80 CPU workers: 2,094 min at alpha 0.01, 135 min at alpha 100. |
| `harvest_raw.py` | 51 s (synthetic) and 67 s (pile) after model load, one GPU. |

## Setup as implemented

### Co-activation harvest (`cooccurrence/`)

- Corpus: `monology/pile-uncopyrighted`, split `train`, streaming, pinned to the revision that
  is current when the run starts (the committed statistics: revision
  `3be90335b66f24456a5d6659d9c8d208c0357119`). Worker `rank` reads
  `dataset.shard(num_shards, rank)`; the committed statistics used 4 shards. Documents whose
  text is empty or whitespace are skipped but still count toward the document index.
- Tokenization: each document separately, BOS prepended, truncated to 1024 tokens. Documents
  are buffered 256 at a time and sorted by length to form batches of 16.
- Model: `google/gemma-2-9b` in bfloat16, truncated to the blocks up to the highest hooked
  layer. Hook point: the output of block 11 (`model.model.layers[11]`).
- SAE: `gemma-scope-9b-pt-res`, `layer_11/width_16k/average_l0_118`, loaded with `sae_lens`
  and cast to bfloat16.
- Tokens included: every position that is not padding and not in
  `tokenizer.all_special_ids` (this excludes BOS).
- A latent fires at a token if its activation is > 0. The harvest accumulates the firing count
  `f_i` and the same-token co-firing count `c_ij` for all pairs. The diagonal of the saved
  matrix is zero; it equals `latent_firing_counts`.
- Each worker stops at the first batch that takes it past 250M valid tokens. Total:
  N = 1,000,022,790 tokens from 1,935,552 documents.
- Top documents: per latent, the 50 documents with the most firing tokens within the
  1024-token prefix. `top_docs.npz` stores `doc_ids`, `doc_ranks` and `fire_counts`;
  `doc_ids[i, k]` is the index of the document in the streaming order of
  `dataset.shard(num_shards, index=doc_ranks[i, k])` at the pinned revision. Slots with
  `fire_counts == 0` are unused. Recomputed firing counts agree with the stored ones up to
  bfloat16 batching effects (about 2% of near-threshold firings can flip).
- Other outputs: `activation_sums.npy` and `activation_sumsq.npy` (sums of each latent's
  activation and its square over valid tokens, so the mean when firing is
  `activation_sums / latent_firing_counts`), `l0_histogram.npy` (distribution of per-token L0),
  `metadata.json` (`num_tokens` is N).
- `harvest.py` writes cumulative snapshots at 1M, 10M, 100M and 1B total tokens. The figures
  use the 1B snapshot (`ckpt_1000M`).

### Edge weights (`sweep.py`)

With `p_i = f_i / N` and `p_ij = c_ij / N`:

- `cosine`: decoder rows normalized to unit length, `max(0, d_i . d_j)`. Does not use the corpus.
- `pmi`: `log(p_ij / (p_i p_j))` for pairs with `c_ij >= 10`, zero for other pairs; negative
  values set to zero.
- `npmi`: the PMI above divided by `-log p_ij`; negative values set to zero.
- `jaccard`: `c_ij / (f_i + f_j - c_ij)` for pairs with `c_ij >= 10`, zero for other pairs.
- `ising` (mean-field): restricted to latents with `f_i >= 100` (16,379 of 16,384).
  `C = 4 (p_ij - p_i p_j)` with `p_ii = p_i`; `1e-4 x mean(diag C)` is added to the diagonal;
  `J = -inv(C)`; the weight is `|J_ij|`. No co-firing floor is applied.
- `plm`: `|J_ij|` from `plm_ising.py` (below).

The diagonal is set to zero. A graph keeps the top K pairs by weight (the edge budget): the
threshold is the K-th largest value over the upper triangle and every pair with a weight at or
above it is kept. If fewer than K pairs are positive, all positive pairs are kept. 3M edges is
2.24% of the 134,209,536 pairs. All graphs have 16,384 nodes.

### Community detection and scoring (`sweep.py`)

- Leiden (`--algo leiden`, default): `leidenalg.find_partition(G,
  leidenalg.RBConfigurationVertexPartition, weights="weight", resolution_parameter=gamma,
  n_iterations=-1, seed=seed)` on an `igraph` graph. This maximizes modularity with resolution
  parameter gamma (configuration null model), iterating until a pass makes no improvement.
  Versions used: leidenalg 0.12.0, igraph 1.0.0.
- Louvain (`--algo louvain`): `networkx.community.louvain_communities(G, weight="weight",
  resolution=gamma, seed=seed)`, networkx 3.4.2.
- Resolutions: `np.logspace(0, 4, 121)` (ratio 1.0798 between neighbours). Seeds: 0, 1, 2.
- Score of a partition: `max over communities S of |S n R| / |S u R|`, R the reference set.
- Reference set R: the 20 latents selected by `sae_tiling/tiling.py` for run
  `width_16k_l0_118_c10to150w160`: 163, 774, 922, 1117, 2688, 3337, 8584, 8845, 8998, 9282,
  11106, 11600, 12027, 12140, 13055, 14616, 15463, 15600, 15937, 16136.
- Each sweep file holds `config` and one record per (edge budget, resolution, seed) with
  `max_iou`, `best_size`, `best_intersection`, `best_community` (latent ids), `n_communities`
  and `seconds`. `sweep.py` prints, per budget, the threshold and how many of the 190 pairs
  inside R are edges.

### Pseudolikelihood couplings (`plm_ising.py`)

- Codes: the unsharded stream of the same dataset from its first document, same tokenization
  and token exclusions as the co-activation harvest (batches of 32), model and SAE in
  bfloat16. The binary firing pattern of the first 2,000,000 valid tokens is stored (4,032
  documents).
- Fit: 500,000 of those rows sampled without replacement (`np.random.default_rng(42)`). For
  each latent with a firing rate strictly between 0 and 1 (16,379),
  `LogisticRegression(penalty="l1", C=1/alpha, solver="liblinear", max_iter=1000, tol=1e-4,
  random_state=42)` predicts its firing from all other latents' firing. `J_ij = b_ij / 4`,
  then `J` is symmetrized by averaging with its transpose.
- alpha = 0.01 gives 77.2M nonzero pairs; alpha = 100 gives 886,440, fewer than the 3M budget,
  so that graph uses all of them.

### The community used by the other figures

`tiling_sets.py` and `harvest_raw.py` take, from
`data/sweeps/sweep_ising_1000M_c10to150w160ref_leiden.json`, the record with the highest
`max_iou`, ties broken toward the smaller community and then by position in the file:
mean-field Ising weights, 3M edges, Leiden resolution 199.526, seed 2. The community has 21
latents, 17 of them in R (IoU 17/24 = 0.708). In the community only: 5241, 9323, 9546, 11492.
In R only: 9282, 12140, 15937. Four records tie at this IoU (resolution 199.53 with seeds 0
and 2, 215.44 with seed 0, 232.63 with seed 1) and all four hold the same 21 latents. Figure 1
plots seed means (peak 0.699), so its peak is lower than this single-partition value.

### Tuning curves by membership (`tiling_sets.py`)

Uses the per-count sums of the reference tiling run (`harvest.npz`: synthetic prose, widths
20-159, 2,800 documents, character counts 10-150, 630,192 token positions). For each latent in
the union of the two sets (24 latents):
`p(fires | count) = tokens with activation > 0 at that count / tokens at that count`. Latents
are ordered by preferred count (the mean count weighted by the normalized tuning curve). The
JSON also holds the centroid PCA (6 components, sign-aligned to the centroids-by-layer figure
of `prose_character_count`), decoder directions in PCs 1-3, and reconstruction centroids for
the manual, community and union sets; the figure uses the tuning curves and membership only.

### Raw activation harvest (`harvest_raw.py`)

- Model in bfloat16 truncated to blocks 0-11, hook on the output of block 11. The SAE runs in
  float32 on activations cast to float32. (The co-activation harvest runs the SAE in bfloat16.)
- Gate: a token is a candidate if any of the 24 latents in the union of the community and the
  reference set has activation > 0. A reservoir sample of 60,000 candidates is kept per corpus
  (`np.random.default_rng(0)`), with the residual vector (float16), the 24 activations, the
  character count, the token id and the document index.
- Character count: characters on the current line up to and including the token. A token whose
  decoded string contains a newline resets the count to the number of characters after its
  last newline.
- `--corpus synthetic`: paragraphs of `agentlans/project-gutenberg-top100` (config `en`, split
  `train`) with more than 50 words, shuffled with `random.seed(0)`. For each width from 20 to
  160 the scan order is reshuffled and the first 20 paragraphs are taken whose longest word fits
  the width, whose length is at least `10 * width // 2` characters and which `textwrap.wrap`
  to at least 10 lines; the first 50 lines are kept and joined with newlines, with a final
  newline. 2,820 documents, each tokenized with BOS and run alone. The first 2,800 (widths
  20-159) are the documents of the reference tiling run, which uses the same generator and seed
  and stops at width 159. Valid tokens: those after the third newline token, excluding newline
  tokens. 716,342 valid tokens, 715,786 candidates.
- `--corpus pile`: the unsharded stream of `monology/pile-uncopyrighted` from its first
  document (same revision as above), tokenized as in the co-activation harvest. Nothing excludes
  documents that the co-activation harvest also read. The scan stops at the first batch past
  3,000,000 valid tokens: 3,009,477 valid tokens, 5,888 documents, 853,225 candidates. Counts
  run from the document start until the first newline; those tokens are flagged `pre_newline`.
- The mean residual over all valid tokens is saved as `bg_mean`.

### Community point clouds (`project_community.py`, `fig_pointclouds_2x2.py`)

- Token selection, from the 60,000 sampled tokens per corpus: a community latent counts only
  if it fires on at least 30 of the sampled tokens (all 21 do), and a token is kept if some
  community latent's activation is at or above the 10th percentile of that latent's nonzero
  activations. Kept: 42,892 (Pile), 59,777 (synthetic).
- Projection column: `basis` = right singular vectors of the 21 decoder rows (uncentered SVD,
  singular values > 1e-8); `A = (X - mean of the kept tokens) @ basis.T`; `PCA().fit(A)`;
  PCs 1-3. The span holds 1.6% of the variance of the kept Pile activations (2.2% on synthetic).
- Reconstruction column: `Z @ D_S`, the community latents' activations times their decoder
  rows, without the decoder bias; `PCA(n_components=4)`; PCs 1-3.
- PCA is fit on all kept tokens. 6,000 of them are plotted (`np.random.default_rng(0)`, Pile
  drawn first).
- The JSON also holds PCA of the raw activations, the projection onto the centroid PCs, and a
  second centering (the mean over all valid tokens); the figure does not use them.
- Colour in the figure: grey by default; the checkbox colours points by character count,
  clipped at 160; tokens before a document's first newline stay light grey.

### Centroids versus raw activations (`fig_centroid_pcs_raw.py`)

- Centroids: per-count mean of the layer-11 residual stream for counts 10-150 from
  `prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz` (both document halves of
  that harvest summed; the same 2,820 synthetic documents as `harvest_raw.py`, widths 20-160,
  636,979 token positions). SVD of the centroids minus their unweighted mean; top 3 right
  singular vectors. They explain 51.8%, 22.7% and 14.8% of centroid variance.
- Raw points: `(x - mean of centroids) @ pcs.T`.
- Synthetic panel: 6,000 drawn from all 60,000 sampled tokens.
- Pile panel: 6,000 drawn from the 47,170 sampled tokens on which some community latent has
  activation > 0.

### Where the figures differ from each other

- Token populations. The 2x2 figure applies the 30-firing and 10th-percentile rules (42,892
  Pile tokens, 59,777 synthetic); the appendix figure does not (47,170 Pile tokens with any
  community activation > 0; all 60,000 synthetic tokens). The 6,000 plotted points are
  different draws in the two figures.
- Both start from the same reservoir, which is gated on the 24 union latents, not on the 21
  community latents alone.
- Centroid basis. The appendix figure computes it by SVD from the `prose_character_count`
  centroid harvest (widths 20-160, 636,979 token positions; explained variance 0.518, 0.227,
  0.148). `tiling_sets.py` and `project_community.py` compute theirs with
  `sklearn.decomposition.PCA` from the `sae_tiling` harvest (widths 20-159, 630,192 token
  positions; 0.517, 0.227, 0.148). The figures in this directory display only the first of
  these two bases.
- IoU. Figure 1 shows means over seeds (peak 0.699); the community comes from the best single
  partition (0.708).
- `sklearn` PCA with `n_components` set and more than 1,000 features uses a randomized solver
  with no fixed seed (`tiling_sets.py`: centroid PCA; `project_community.py`: reconstruction,
  raw-activation and centroid PCAs). In repeated runs of `project_community.py` only the
  raw-activation panel changed (coordinates by up to 0.004); the projection and reconstruction
  panels, which are the ones in the 2x2 figure, came out identical each time.

### Quoted numbers

Peak IoU of a weight is the maximum over resolutions of the mean of `max_iou` over the three
seeds, at one `edge_budget`, from the sweep file of that weight.

| Weight | Leiden, 3M | Leiden, 100k | Louvain, 3M |
|---|---|---|---|
| decoder cosine | 0.542 | 0.481 | 0.488 |
| PMI | 0.501 | 0.050 | 0.425 |
| NPMI | 0.500 | 0.267 | 0.500 |
| Jaccard | 0.486 | 0.625 | 0.486 |
| mean-field Ising | 0.699 (resolution 199.5) | 0.182 | 0.593 |
| pseudolikelihood, alpha 0.01 | 0.524 | 0.273 | 0.408 |
| pseudolikelihood, alpha 100 | 0.680 | 0.622 | 0.643 |

For mean-field Ising weights, 85 of the 190 pairs inside R are among the top 3M edges
(threshold 0.6164) and 3 are among the top 100k (threshold 5.094).

## Data

Committed:

- `figures/`: the four blog figures.
- `data/sweeps/*.json`: 14 sweep files (0.3 to 2.5 MB each). `*_leiden.json` are the Leiden
  sweeps (budgets 3M and 100k); the files without the suffix are the Louvain sweeps (budgets
  3M, 1M, 300k, 100k). The Louvain files for the co-activation and cosine weights name the
  algorithm under the key `louvain` instead of `community_algo`.
- `data/gemma-2-9b-tiling-sets.json` (`tiling_sets.py`),
  `data/gemma-2-9b-bhalla-projection-community.json` (3.0 MB, `project_community.py`),
  `data/gemma-2-9b-pointcloud-2x2.json` (`fig_pointclouds_2x2.py`),
  `data/centroid-pcs-raw-activations-gemma-2-9b-layer11.json` (`fig_centroid_pcs_raw.py`).
- `data/raw_pile.json`, `data/raw_synthetic.json`: metadata of the raw harvests.
- `data/plm/*.json`: metadata of the stored codes and of the two fits.
- `cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M/metadata.json` and
  `latent_firing_counts.npy` (66 KB) in the same directory.

Published as a release file: the co-activation count matrix of the 1B-token harvest,
`cooccurrence_counts.npy` (1.07 GB; `uint32`, 16384 x 16384, symmetric, zero diagonal). It is too
large for the repository and is attached to the release `data-v1`. Download it into place from
the repository root:

```
curl -L -o sae_clustering/cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M/cooccurrence_counts.npy \
  https://github.com/simplex-safety/character-counts/releases/download/data-v1/cooccurrence_counts.npy
```

SHA-256: `7666dbe0eba50d232e913d3f555e6caa493693eb359200d24d5c0a07b338b31b`. With this file,
`sweep.py` runs on CPU for the edge weights `ising`, `pmi`, `npmi` and `jaccard` without the
harvest (`cosine` needs no counts; `plm` needs the couplings from `plm_ising.py`).

The GPU harvests are not bit-reproducible across machines. `tiling_sets.py` run on a new
harvest of the reference tiling run gave the same latent sets, order and membership as the
committed JSON, with tuning-curve probabilities differing by up to 0.004 and centroid
coordinates by up to 0.003.

Not committed (`*.npy`, `*.npz`); regenerate with the script named:

| File | Size | Script |
|---|---|---|
| `cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M/cooccurrence_counts.npy` | 1.07 GB | download (above), or `cooccurrence/run_shards.py`, then `cooccurrence/merge.py` |
| `.../activation_sums.npy`, `activation_sumsq.npy`, `l0_histogram.npy`, `top_docs.npz` | 11 MB together | `cooccurrence/run_shards.py`, then `cooccurrence/merge.py` |
| `data/raw_pile.npz`, `data/raw_synthetic.npz` | 434 MB each | `harvest_raw.py --corpus pile`, `--corpus synthetic` |
| `data/sae_subset.npz` | 0.7 MB | `harvest_raw.py` (either corpus) |
| `data/plm/codes_layer11_l0118_2M.npz` | 985 MB | `plm_ising.py` |
| `data/plm/J_layer11_l0118_fit500k_alpha0.01.npz`, `..._alpha100.0.npz` and `*_fields.npy` | 805 MB, 10 MB | `plm_ising.py`, `plm_ising.py --alpha 100` |

`run_shards.py` writes per-rank partial sums to `cooccurrence/results/shards/rank_{i}/` (same
files, with `meta.json`); they can be deleted after `merge.py`. `merge.py` only merges a
checkpoint that every rank has written, and skips one that already has a `metadata.json`.

Recipes for the stored statistics:

```python
p_i = firing / num_tokens; p_ij = cooc / num_tokens
pmi = log(p_ij / outer(p_i, p_i)); npmi = pmi / -log(p_ij)   # apply a floor on cooc first
jaccard = cooc / (firing[:, None] + firing[None, :] - cooc)
```

Third-party packages imported by the scripts here: numpy, scipy, scikit-learn, matplotlib,
networkx, igraph, leidenalg, torch, transformers, datasets, huggingface_hub, sae_lens, tqdm.
