# joint_centroids

Centroids of Gemma-2-9B residual stream activations in two variables at once. Tokens of
line-wrapped text are grouped by a pair of variables, the activations in each group are
averaged at every layer, and the resulting centroids are projected onto their top principal
components. There are three experiments: character count x document width (the hero video,
the two index images and two interactive figures), character count x line number (one figure
and its decomposition into the two marginal structures), and character count at two document
widths, 150 and 200 (one figure).

## Figures

All commands are run from the repository root. Harvest scripts take an optional device
argument (default `cuda:0`). GPU runtimes are for one GPU.

| Blog figure (in `figures/`) | What it shows | Commands, in order | GPU and rough runtime | Inputs |
|---|---|---|---|---|
| `joint_width_char_sweep_e18_a-20_slider.mp4` | Hero video. Width x count centroids in their top 3 PCs, swept over layers 0-41 at a fixed camera angle. | `uv run joint_centroids/harvest_width_count.py`<br>`uv run joint_centroids/make_hero_video.py` | Harvest: GPU, 35 min. Video: CPU, 2 min, 7 GB of RAM. | `data/centroids_gemma-2-9b.npz`, `fonts/STIXTwoText.ttf`, the `ffmpeg` binary |
| `sq_joint_L11_e30a-60.png` | Index image (square). Width x count centroids at layer 11. | `uv run joint_centroids/harvest_width_count.py`<br>`uv run joint_centroids/harvest_width_count_hex.py`<br>`uv run joint_centroids/make_stills.py` | Harvests: GPU, 35 min and 25 min. Stills: CPU, 2 min, 14 GB of RAM. | `data/centroids_gemma-2-9b.npz`, `data/centroids_hex_gemma-2-9b.npz` |
| `ls_joint_L11_hex_L14.png` | Index image (16:9). Width x count centroids at layer 11 beside the period-8 structure of hex character count centroids at layer 14. | same three commands (one run of `make_stills.py` writes both images) | as above | as above |
| `joint-width-char-centroids-by-layer-gemma-2-9b-pc1-3-c10to150-w160.html` | Width x count centroids in their top 3 PCs, with a layer slider. | `uv run joint_centroids/harvest_width_count.py`<br>`uv run joint_centroids/fig_width_count_by_layer.py` | Harvest: GPU, 35 min. Figure: CPU, 2 min, 7 GB of RAM. | `data/centroids_gemma-2-9b.npz`, `widgets/joint-slider-panel.js` |
| `joint-width-char-centroids-gemma-2-9b-layers-8-11-15-c10to150-w160.html` | The same projections at layers 8, 11 and 15 side by side. | the two commands above, then<br>`uv run joint_centroids/fig_width_count_three_layers.py` | CPU, 1 s. | `data/gemma-2-9b-joint-width-char-pc1-3.json`, `widgets/three-layer-panel.js` |
| `joint-line-char-gemma-2-9b-30lines-pc-triples.html` | Line x count centroids in PC triples 1-3, 2-4, 3-5, 4-6, with a layer slider. | `uv run joint_centroids/line_count.py` | GPU, 25 min. With `--skip-harvest` (rebuild the HTML from the JSON): CPU, 15 s. | `widgets/linechar-slider-panel.js` |
| `joint-line-char-decomposition-gemma-2-9b-30lines.html` | Count centroids, line centroids, their sum, and the joint line x count centroids, with the fraction of variance of the joint centroids that the sum reproduces. | `uv run joint_centroids/line_count.py`<br>`uv run joint_centroids/fig_line_count_decomposition.py` | Harvest: GPU, 25 min. Figure: CPU, 2 min, 3 GB of RAM. | `data/centroids_gemma-2-9b-30lines.npz`, `widgets/decomposition-panel.js` |
| `count-centroids-width150-vs-width200-gemma-2-9b-c10to150.html` | Count centroids of the same paragraphs wrapped at width 150 and at width 200, in a shared projection, with a layer slider. | `uv run joint_centroids/harvest_width150_vs_200.py`<br>`uv run joint_centroids/fig_width150_vs_200.py` | Harvest: GPU, 5 min. Figure: CPU, 5 s. | `data/centroids_width150_vs_200_gemma-2-9b.npz`, `widgets/mixing-panel.js` |

Requirements beyond the Python environment: `make_hero_video.py` calls the `ffmpeg` binary,
which must be on `PATH`. The interactive HTML figures import three.js from
`https://esm.sh/three@0.160.0` when they are opened. `fonts/STIXTwoText.ttf` (STIX Two Text,
version 2.13) is used for the "Layer N" label of the video. It is licensed under the SIL Open
Font License, Version 1.1; the licence text is in `fonts/OFL.txt`.

## Setup as implemented

### Common to all experiments

- **Model.** `google/gemma-2-9b`, loaded with `AutoModelForCausalLM` in `bfloat16`.
- **Hook point.** The output of each of the 42 decoder blocks, `model.model.layers[i]` for
  i = 0..41: the residual stream after block i. Layer numbers in the figures are these
  indices. The embedding output is not recorded. Three harvests use PyTorch forward hooks;
  `line_count.py` uses an nnsight trace of the same module outputs.
- **Forward passes.** One document per forward pass, with the BOS token first. No batching and
  no padding.
- **Prose source.** The Hugging Face dataset `agentlans/project-gutenberg-top100`, config
  `en`, split `train`. Only paragraphs with more than 50 whitespace-separated words are
  used (69,617 paragraphs). Paragraphs are wrapped with `textwrap.wrap(text, width=W)` with
  default options, and paragraphs that contain a word longer than W are skipped. The dataset
  revision is not pinned.
- **Document width.** The wrap width W passed to `textwrap`. Realized prose lines are at most
  W characters long; hex lines are exactly W characters long.
- **Character count.** The number of characters since the last newline, with the current
  token's characters included: the running sum of `len(tokenizer.decode([token_id]))`. A token
  whose decoded text contains a newline resets the count to the number of characters after
  its last newline, and is never averaged.
- **Centroids.** The mean activation of all tokens in a group. Activations are cast to
  float32 and summed per group on the GPU, then divided by the number of tokens. Centroids are
  stored as float32.
- **PCA.** `sklearn.decomposition.PCA(n_components=k, svd_solver="randomized",
  random_state=0)`, fit separately at each layer on that layer's centroids cast to float64.
  Every centroid has equal weight, whatever its number of tokens, and the PCA centres on the
  unweighted mean of the centroids. Signs are then aligned across layers: a PC is multiplied
  by -1 if the dot product of its coordinates with the same PC's coordinates at the previous
  layer is negative.
- **Display.** For the HTML figures the PC coordinates are quantized to uint16 per PC and
  per layer. The widgets centre each cloud and scale it, with equal aspect, so that its
  longest side fills the pane. This is done per layer and per pane, so sizes are not
  comparable between layers or between panes.

### Character count x document width

Used by the hero video, the two index images, and the by-layer and three-layer figures.
Harvest: `harvest_width_count.py`.

- **Corpus.** The paragraphs are shuffled once (`random.seed(0)` immediately before the
  shuffle). For each width W = 20..160, the paragraphs are scanned in that one order and the
  first 300 that qualify are used. A paragraph qualifies at width W if it has no word longer
  than W and wraps to at least 25 lines. It is cut to its first 25 lines, joined with
  newlines, with no trailing newline. This gives 300 documents of exactly 25 lines per width
  and 42,300 documents in all. Every width scans the same order, so the same paragraph can
  appear at many widths. At large widths only long paragraphs qualify. A document longer
  than 2,048 tokens would be truncated to that length before BOS is added.
- **Excluded lines.** The first three. The token walk starts at the third newline token.
- **Ranges.** Widths 20-160. A token with count c in a document of width W is accumulated
  into cell (c, W) if 10 <= c <= min(W, 150).
- **Number of centroids.** 11,366. Cells with count greater than width do not exist, so
  width W contributes min(W, 150) - 9 cells.
- **Minimum samples.** No threshold. The script asserts that no cell is empty. The smallest
  cell has 1,118 tokens and the median cell has 1,449.
- **PCA.** 3 components per layer on the 11,366 centroids.
- **Colour.** Hue = (1 - min(c / W, 1)) x 240 degrees: blue at the start of a line, red
  where the count reaches the document width. Lightness = 0.75 - 0.45 x (W - 20) / 140: wide
  documents are darker. Saturation 0.8.

Per figure:

- **By-layer figure** (`fig_width_count_by_layer.py`). All 42 layers on a slider that marks
  layers 11-14 and opens at layer 11. Initial camera: elevation 18, azimuth -110 (the
  video's view turned by 90 degrees).
- **Three-layer figure** (`fig_width_count_three_layers.py`). Layers 8, 11 and 15. The
  coordinates are copied from the by-layer figure's JSON; nothing is recomputed. Initial
  camera (elevation, azimuth) in degrees: (50, 60), (18, -110), (50, 120).
- **Hero video** (`make_hero_video.py`). All 42 layers, camera fixed at elevation 18,
  azimuth -20. Each layer's projection is divided by its largest absolute coordinate, so
  scale is not comparable between layers. Each layer is held for a number of frames: 10 for
  layers 9-15, 1 for the other layers, 6 for layer 0 and 15 for layer 41. The frames between
  two layers are linear interpolations of the two layers' projections with a smoothstep
  weight (15 frames between consecutive layers within 9-15, 2 elsewhere). These in-between
  frames are not data. A grey copy of the cloud is drawn flattened onto a floor below it.
  284 frames at 30 fps (9.5 s), rendered at 1540 x 1540 pixels and encoded by ffmpeg as
  H.264 with `-crf 28 -preset slow -pix_fmt yuv420p`.
- **Index images** (`make_stills.py`). The prose cloud is drawn as in the video (same
  per-layer rescaling, colours and floor shadow) at layer 11: elevation 30, azimuth -60 in
  the square image; elevation 18, azimuth -20 in the 16:9 image. Each render is cropped to
  its content and padded with white to the target aspect ratio.

### Hex panel of the 16:9 index image

Harvest: `harvest_width_count_hex.py`. Only `ls_joint_L11_hex_L14.png` uses it.

- **Corpus.** Random hex strings, not prose. `random.seed(0)` is called at the start of the
  script. For each width W = 20..160, 100 documents are generated in order. Each document
  first draws its alphabet (lowercase `0-9a-f` or uppercase `0-9A-F`, equal probability) and
  then 25 lines of exactly W characters drawn uniformly from it, each line followed by a
  newline. 14,100 documents in all.
- **Grouping.** As for prose: first three lines excluded, cell (c, W) for
  10 <= c <= min(W, 150), 11,366 cells. No threshold; the smallest cell has 1,865 tokens
  and the median cell has 1,939.
- **Panel.** Layer 14, whereas the prose cloud beside it is layer 11. Count-only centroids
  for counts 11-80 are formed as the token-weighted mean, over widths, of the hex (c, W)
  centroids at each count, and are mean-centred over the 70 counts. cos(2 pi c / 8) and
  sin(2 pi c / 8) are fit to them by least squares; the two fitted coefficient vectors are
  orthonormalized (QR) to give the two in-plane axes. The depth axis is the minimum-norm
  least-squares direction that predicts the count from the centroids after the three prose
  PCs of layer 14 and the plane have been projected out. In-plane coordinates are divided by
  their largest absolute value and the depth coordinate by its own. The panel is drawn in
  orthographic projection at elevation 8, azimuth -90, so the plane faces the viewer. Points
  are coloured by count (hue 240 -> 0 degrees from count 11 to 80, lightness 0.45, saturation
  0.8) and joined by a line in count order.

### Character count x line number

Harvest and figure: `line_count.py`. Decomposition: `fig_line_count_decomposition.py`.

- **Corpus.** `random.seed(0)` is called at the start of the script, before the model and
  the dataset are loaded. The paragraphs are shuffled once. Then, for each width W = 20..160,
  the paragraph order is shuffled again (each shuffle starts from the previous width's
  order) and 200 documents are built by walking that order once, skipping paragraphs with a
  word longer than W. No paragraph is used twice within a width. A document is built by
  joining consecutive paragraphs with single spaces and wrapping the joined text. Paragraphs
  are added until their total length (counting one separator per paragraph) is at least
  30 x W characters and the joined text wraps to at least 30 lines. The document is the
  first 30 lines, each followed by a newline. This gives 200 documents of exactly 30 lines
  per width and 28,200 documents in all. Because every document has 30 lines at every
  width, line number is independent of width.
- **Excluded lines.** None. The token walk starts at the first token after BOS.
- **Line number.** The number of newline characters seen so far in the document, plus one.
  The first line is line 1.
- **Ranges.** Lines 1-30, counts 10-150, widths 20-160 pooled. A cell (c, l) therefore
  averages over all widths in which count c occurs, which are the widths W >= c.
- **Number of centroids.** 4,230 = 30 lines x 141 counts.
- **Minimum samples.** Cells with fewer than 10 tokens are dropped. None are: the smallest
  cell has 438 tokens and the median cell has 3,612 (15,209,892 tokens in all).
- **PCA.** 6 components per layer on the 4,230 centroids. The figure shows PC triples 1-3,
  2-4, 3-5 and 4-6 in four panes. The slider marks layers 11-14 and opens at layer 11.
- **Colour.** Hue goes from 240 degrees (blue) at count 10 to 0 degrees (red) at count 150.
  Lightness goes from 0.85 on line 1 to 0.25 on line 30. Saturation 0.8.

Decomposition figure, computed per layer from the joint centroids mu(c, l) and their token
counts n(c, l):

- **Marginals.** mu_c is the n-weighted mean of mu(c, l) over the 30 lines; mu_l is the
  n-weighted mean of mu(c, l) over the 141 counts. They equal the count-only and line-only
  centroids of the same tokens. Those tokens have counts 10-150, so mu_l does not include
  tokens with count below 10 or above 150.
- **Sum.** g is the n-weighted mean of all cells (the mean over all tokens). The sum for
  cell (c, l) is mu_c + mu_l - g.
- **Reported fraction of variance.** 1 - sum((mu - sum)^2) / sum((mu - m)^2), where m is the
  unweighted mean of mu over the 4,230 cells and both sums run over all cells and all 3,584
  residual dimensions with every cell weighted equally. It is 0.788 at layer 0, reaches its
  maximum of 0.921 at layer 11, and is 0.814 at layer 41.
- **Panes.** Count centroids (141 points), line centroids (30 points), sum and joint (4,230
  points each). Each pane has its own PCA with 3 components, sign-aligned to the same pane
  at the previous layer.
- **Rotation of the sum pane.** After the PCA, the sum pane's coordinates are multiplied by
  the orthogonal 3 x 3 matrix that brings them closest, in least squares, to the joint
  pane's coordinates at the same layer (`scipy.linalg.orthogonal_procrustes`). The matrix is
  orthogonal with no constraint on its determinant, so it may include a reflection.
  Distances between points of the pane are unchanged.
- **Colour.** As in the line x count figure. A marginal pane uses the middle value of the
  variable it averages over (line 15.5 for the count pane, count 80 for the line pane), and
  its points are joined by a line.

### Count centroids at width 150 versus width 200

Harvest: `harvest_width150_vs_200.py`. Figure: `fig_width150_vs_200.py`.

- **Corpus.** The paragraphs are shuffled once (`random.seed(0)` immediately before the
  shuffle). The first 2,000 paragraphs in that order that have no word longer than 150
  characters and that wrap to at least 10 lines at width 200 are selected. Each is wrapped
  at width 150 and at width 200 and cut to its first 10 lines, joined with newlines, with no
  trailing newline. This gives 2,000 documents of exactly 10 lines per width, 4,000 in all,
  from the same paragraphs. Because both are cut to 10 lines, a width-200 document contains
  about a third more of its paragraph than the width-150 document.
- **Excluded lines.** The first three, so lines 4-10 are used.
- **Ranges.** Counts 10-150 at both widths: 141 centroids per width, 282 in all. At width
  150 a token at count 150 is at the nominal end of its line; at width 200 every counted
  token is at least 50 characters from it.
- **Minimum samples.** No threshold. The script asserts that no cell is empty. The smallest
  cell has 2,547 tokens and the median cell has 3,059.
- **PCA.** 3 components per layer, fit on the 282 centroids of both widths stacked, so both
  curves are shown in the same projection. All 42 layers are on the slider, which opens at
  layer 14.
- **Colour.** Width 150 in blue (hue 215 degrees), width 200 in orange (hue 28 degrees),
  saturation 0.85, lightness from 0.72 at count 10 to 0.30 at count 150.
- **Printed diagnostic.** For each layer the script prints the distance between the two
  centroids at counts 50, 100, 130, 140 and 150 in the full residual space, divided by the
  arc length of the width-200 curve.

### Differences between the experiments

| | Width x count | Hex panel | Line x count | Width 150 vs 200 |
|---|---|---|---|---|
| Text | prose | random hex | prose | prose |
| Widths | 20-160 | 20-160 | 20-160 | 150 and 200 |
| Documents per width | 300 | 100 | 200 | 2,000 |
| Lines per document | 25, one paragraph cut to length | 25 | 30, consecutive paragraphs joined and cut to length | 10, one paragraph cut to length |
| Paragraph order | one shuffle, same order for every width | - | reshuffled for every width | one shuffle, same paragraphs at both widths |
| Lines excluded | first three | first three | none | first three |
| Counts | 10 to min(W, 150) | 10 to min(W, 150) | 10-150 | 10-150 |
| Centroids | 11,366 | 11,366 | 4,230 | 282 |
| Trailing newline | no | yes | yes | no |

## Data

Committed (small JSON written by the figure scripts and embedded in the HTML figures):

| File | Size | Written by |
|---|---|---|
| `data/gemma-2-9b-joint-width-char-pc1-3.json` | 3.9 MB | `fig_width_count_by_layer.py` |
| `data/three-layers.json` | 0.35 MB | `fig_width_count_three_layers.py` |
| `data/gemma-2-9b-linechar-30lines.json` | 2.9 MB | `line_count.py` |
| `data/gemma-2-9b-linechar-decomposition-30lines.json` | 3.0 MB | `fig_line_count_decomposition.py` |
| `data/centroid-mixing.json` | 0.1 MB | `fig_width150_vs_200.py` |

With these files, `fig_width_count_three_layers.py` and `line_count.py --skip-harvest` run
without a GPU and without the large arrays.

Not committed (`*.npz` is ignored by git); regenerate with the harvest scripts:

| File | Shape (float32) | Size | Regenerate with |
|---|---|---|---|
| `data/centroids_gemma-2-9b.npz` | 42 x 11,366 x 3,584 | 6.8 GB | `uv run joint_centroids/harvest_width_count.py` |
| `data/centroids_hex_gemma-2-9b.npz` | 42 x 11,366 x 3,584 | 6.8 GB | `uv run joint_centroids/harvest_width_count_hex.py` |
| `data/centroids_gemma-2-9b-30lines.npz` | 42 x 4,230 x 3,584 | 2.55 GB | `uv run joint_centroids/line_count.py` |
| `data/centroids_width150_vs_200_gemma-2-9b.npz` | 42 x 2 x 141 x 3,584 | 170 MB | `uv run joint_centroids/harvest_width150_vs_200.py` |

Each archive also stores the group labels (`cell_counts` with `cell_widths` or `cell_lines`,
or `widths` and `counts`) and `cell_n`, the number of tokens averaged into each centroid.
The first two harvests keep the per-group sums for all layers on the GPU (6.8 GB) in addition
to the model; `line_count.py` keeps 2.55 GB.
