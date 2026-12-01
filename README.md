# character-counts

Code for the blog post and paper **"What does it take to find a feature manifold?"** (Michaud, Ray,
Chaudhari, Shai, 2026): a case study of how language models represent character count, how sparse
autoencoders tile that representation, whether clustering SAE latents can rediscover it, a periodic
character count representation on hexadecimal strings, joint representations of character count
with line number and line width, and a theoretical account of the count x width sheet with toy
transformers.

The repository is organised so that each figure in the post can be traced to the script that makes
it. Most experiments use Gemma-2-9B and the Gemma Scope SAEs.

## Layout

| Directory | Part of the post | Contents |
|---|---|---|
| [`prose_character_count/`](prose_character_count/) | "Locating the manifold" | Centroids by character count on line-wrapped prose, across layers |
| [`sae_tiling/`](sae_tiling/) | "A close look at SAE tiling", "Tilings are canonical across dictionary size but not across sparsity", "SAEs don't separate co-occurring manifolds" | Which SAE latents tile the manifold, their tuning curves, and how tilings change with dictionary size, sparsity and line width |
| [`sae_clustering/`](sae_clustering/) | "Re-discovering the character count manifold" | Co-activation statistics over The Pile, Leiden community detection, point clouds of raw activations |
| [`hex_periodic/`](hex_periodic/) | "A novel periodic character count representation" | The community of periodic latents, hex centroids, Fourier analysis, universality across models |
| [`hex_periodic_ablations/`](hex_periodic_ablations/) | "Causal role of periodic representations" | Ablating the period-8 and period-4 planes |
| [`joint_centroids/`](joint_centroids/) | "Centroids in multiple variables", "Visualizing model computation across layer", "Centroids can subtly mix together features" | Centroids by line number x count and by width x count; width 150 versus 200 |
| [`linewrap_theory/`](linewrap_theory/) | "A theoretical account of the count x width sheet" and the appendix "Technical details of the predictive-generator analysis and toy models of the count x width manifold" | The synthetic line-wrap process, its predictive states and forecast embeddings, the toy transformer, and the toy-versus-Gemma comparisons |
| [`tracing_steering/`](tracing_steering/) | Appendix "Tracing and steering c, r, and w" | Linear probes, the variance decomposition with its nulls, width-conditioned count steering with newline-attention masks, and the width injection at newline tokens |

`linewrap_theory/` is its own uv project (Python 3.12, pinned versions), because its published
files reproduce byte for byte only with those versions; its README gives the commands.

Each directory has a README with a table of its figures, the commands that produce them in order,
and a "Setup as implemented" section that states the corpus, the tokens included, the layers and
every threshold exactly as the code has them. Where two figures use different setups, the README
says so.

## Setup

```
uv sync
```

This installs the dependencies in `pyproject.toml` at the versions in `uv.lock`, which are the
versions the experiments were run with.

Other requirements:

- A GPU for the scripts named `harvest_*.py` and `run_*.py`. Gemma-2-9B is run in `bfloat16`; the
  largest harvest keeps a further 7 GB of accumulators on the GPU (outside `tracing_steering/`, whose
  harvests keep more; see its README).
- Hugging Face access to the gated models (`google/gemma-2-9b`, the other Gemma checkpoints and
  `meta-llama/Llama-3.1-8B`). The Gemma Scope SAEs, the Project Gutenberg dataset
  (`agentlans/project-gutenberg-top100`) and `monology/pile-uncopyrighted` are public.
- `ffmpeg` for `joint_centroids/make_hero_video.py`.
- The static figures (PNG/PDF) are set in Times New Roman or Nimbus Roman. Without either font
  matplotlib substitutes another serif and the layout shifts by a pixel or two. The figures in
  `tracing_steering/` are set in STIX, which ships with matplotlib.

## Running things

Run every script from the repository root:

```
uv run <directory>/<script>.py
```

With no arguments a script produces the version of the figure that is in the post. Script names say
what a script needs:

- `harvest_*.py` run a model and record activations (GPU).
- `run_*.py` run an intervention experiment (GPU).
- `fig_*.py` build a figure from saved data (CPU only).
- A few scripts combine a small harvest with the figure and take `--skip-harvest` to rebuild the
  figure from the saved data.

Within each directory, `data/` holds harvest outputs and the JSON behind each figure, `figures/`
holds the figures under the file names used in the post, and `widgets/` holds the JavaScript that
the figure scripts inline into the interactive HTML figures. The HTML figures are self-contained
(data and code inline); the 3D ones load three.js from a CDN when opened.

## Conventions

- **Layers.** "Layer k" is the residual stream at the output of transformer block k, counted from
  zero. The embedding output is not included.
- **Character count.** A token's character count is the number of characters on its line up to and
  including the token's own characters. Tokens containing a newline reset the count and are never
  averaged.
- **Centroids.** A centroid is the mean residual stream vector over all tokens in a group (for
  example, all tokens with the same character count).
- **Documents** are run one per forward pass, with a BOS token for models that use one
  (`models.yaml`). The Gemma-2-9B harvests in `linewrap_theory/` and the experiments in
  `tracing_steering/` run batches of 16 (see their READMEs).

## Figure index

File names are those of the figures as embedded in the post.

| Figure | Directory | Script |
|---|---|---|
| `joint_width_char_sweep_e18_a-20_slider.mp4` | `joint_centroids` | `make_hero_video.py` |
| `sq_joint_L11_e30a-60.png`, `ls_joint_L11_hex_L14.png` | `joint_centroids` | `make_stills.py` |
| `wrapped-widths-gemma-2-9b-w20-40-60.html` | `prose_character_count` | `wrapped_widths.py` |
| `char-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to150-w160.html` | `prose_character_count` | `centroids_by_layer.py` |
| `char-count-tiling-gemma-2-9b-width_16k_l0_118_c10to150w160.html` | `sae_tiling` | `tiling.py` |
| `char-count-document-gemma-2-9b-width_16k_l0_118_c10to150w160-blog.html` | `sae_tiling` | `fig_document.py` |
| `tiling-l0-width-grid-gemma-2-9b.html` | `sae_tiling` | `fig_l0_width_grid.py` |
| `leiden-core-3Medges-1000M-main.png` | `sae_clustering` | `fig_leiden_iou.py` |
| `louvain-vs-manual-tuning-columns-gemma-2-9b-layer11-l0118.html` | `sae_clustering` | `fig_tuning_columns.py` |
| `community-pointclouds-2x2-gemma-2-9b-layer11-l0118.html` | `sae_clustering` | `fig_pointclouds_2x2.py` |
| `hex-periodic-community-maxact-docs-gemma-2-9b-layer11-l0118.html` | `hex_periodic` | `fig_maxact_docs.py` |
| `wrapped-widths-gemma-2-9b-hex-w20-40-60.html` | `prose_character_count` | `wrapped_widths.py --hex` |
| `hex-count-centroids-by-layer-gemma-2-9b-pc1-6-c10to80.html` | `hex_periodic` | `fig_centroids_by_layer.py` |
| `fourier-spectrum-hex-vs-prose-gemma-2-9b-layer12.html` | `hex_periodic` | `fig_fourier_spectrum.py` |
| `hex-periodic-planes-gemma-2-9b-layer12.html` | `hex_periodic` | `fig_periodic_planes.py` |
| `hex-fourier-heatmap-and-plane-gemma-2-9b-gemma-4-31b-qwen3-8b.html` | `hex_periodic` | `fig_heatmap_and_plane.py` |
| `hex-count-centroids-by-layer-qwen3-8b-pc1-6-c10to80.html` | `hex_periodic` | `fig_centroids_by_layer.py qwen3-8b` |
| `periodic-ablation-variable-width-gemma-2-9b.html` | `hex_periodic_ablations` | `fig_variable_width.py` |
| `joint-line-char-gemma-2-9b-30lines-pc-triples.html` | `joint_centroids` | `line_count.py` |
| `joint-line-char-decomposition-gemma-2-9b-30lines.html` | `joint_centroids` | `fig_line_count_decomposition.py` |
| `joint-width-char-centroids-by-layer-gemma-2-9b-pc1-3-c10to150-w160.html` | `joint_centroids` | `fig_width_count_by_layer.py` |
| `joint-width-char-centroids-gemma-2-9b-layers-8-11-15-c10to150-w160.html` | `joint_centroids` | `fig_width_count_three_layers.py` |
| `count-centroids-width150-vs-width200-gemma-2-9b-c10to150.html` | `joint_centroids` | `fig_width150_vs_200.py` |
| `tuning-curves-by-width-gemma-2-9b-layer11-l0118-774-8998-922.html`, `width-count-heatmaps-gemma-2-9b-layer11-l0118-774-8998-922.png` | `sae_tiling` | `fig_width_tuning.py` |
| `centroid-variance-by-pc-gemma-2-9b-c10to150-w160.png` | `prose_character_count` | `fig_variance_by_pc.py` |
| `char-count-tiling-gemma-2-9b-width_16k_l0_118_c1to300.html` | `sae_tiling` | `tiling.py` (counts 1-300; see the directory README) |
| `tiling-across-sparsity-gemma-2-9b-16k-l0-10-60-255.html` | `sae_tiling` | `fig_across_sparsity.py` |
| `centroid-pcs-raw-activations-gemma-2-9b-layer11.html` | `sae_clustering` | `fig_centroid_pcs_raw.py` |
| `periodic-planes-prose-overlap-gemma-2-9b.png` | `hex_periodic` | `fig_prose_overlap.py` |
| `periodic-ablation-variable-width-factors-gemma-2-9b.html` | `hex_periodic_ablations` | `fig_variable_width_factors.py` |
| `periodic-ablation-newline-gemma-2-9b-width48.html` | `hex_periodic_ablations` | `fig_fixed_width.py` |
| `fourier-heatmaps-hex-vs-prose-gemma-2-9b-gemma-4-31b-qwen3-8b.png` | `hex_periodic` | `fig_heatmaps_hex_vs_prose.py` |
| `hex-fourier-heatmaps-all-models.png` | `hex_periodic` | `fig_heatmaps_all_models.py` |
| `fourier-heatmaps-digits-hex-letters-gemma-2-9b.html` | `hex_periodic` | `fig_heatmaps_digits_hex_letters.py` |
| `probe_r2_by_layer.png` | `tracing_steering` | `fig_probe_r2.py` |
| `variance_explained_by_layer.png` | `tracing_steering` | `fig_variance_explained.py` |
| `count_steer_width_agnostic.png` | `tracing_steering` | `fig_steering_width_agnostic.py` |
| `count_steer_remaining_exact_none_vs_rd_all.png` | `tracing_steering` | `fig_steering_masked.py` |
| `newline_width_injection.png` | `tracing_steering` | `fig_newline_width_injection.py` |
| `line-wrap-generator.html` | `linewrap_theory` | none (a hand-written page) |
| `toy_chart_steps_free_explore.html` | `linewrap_theory` | `fig_toy_steps.py` |
| `final_gemma_frames.html` | `linewrap_theory` | `fig_gemma_frames.py` |
| `final_forecast_steps.html` | `linewrap_theory` | `fig_forecast_steps.py` |
| `final_theory_layers_steps.html` | `linewrap_theory` | `fig_theory_vs_centroids.py` |

The two figures of days and months (`days_months_years_3d.html`, `days_months_planes_3d.html`)
reproduce data from Engels et al. (2024) and are not built by this repository.

## Data

Small data files are committed: the JSON embedded in each interactive figure, the SAE tiling
results, the Leiden sweep results, and the ablation curves. Figure scripts that read only these
run without a GPU and reproduce the files in `figures/`.

Large arrays (`*.npz`, `*.npy`: harvested activations, co-activation counts) are not committed.
Figure scripts that read them need the corresponding harvest to be run first. Each directory's
README lists the arrays with their sizes, the script that regenerates each one, and the GPU time
it took. The expensive ones are the co-activation harvest over one billion tokens of The
Pile and the community-detection sweeps in `sae_clustering/`; everything else is minutes to tens of
minutes on one GPU.

One large array is published: the co-activation count matrix from the harvest over The Pile
(1.07 GB) is attached to the release `data-v1`, so the community-detection sweeps can be run
without repeating that harvest. The download command is in `sae_clustering/README.md`, "Data".
Three Gemma-2-9B arrays behind the figures of `linewrap_theory/` are attached to the release
`linewrap-theory-data-v1` (`linewrap_theory/README.md`, "Data").

Activations are computed in `bfloat16` and are not bit-identical across GPU models. A harvest
repeated on different hardware reproduces token counts exactly, selects the same SAE latents, and
changes tuning-curve values in the third decimal place (`sae_tiling/README.md`, "Reproducibility").

## Citation

```
@article{michaud2026charactercount,
  author  = {Michaud, Eric J. and Ray, Kyle J. and Chaudhari, Marmik and Shai, Adam},
  title   = {What does it take to find a feature manifold?},
  journal = {Belief Updates (Simplex Blog)},
  year    = {2026},
  month   = {nov},
  url     = {https://belief-updates.pub/character-counts/}
}
```
