# Builds the two figures showing that latents which tile the character count manifold also
# respond to the number of characters remaining on the line.
#
# What it does: for three latents of the Gemma Scope SAE at layer 11 of gemma-2-9b (16k
# latents, average L0 118) that are in the selected set of the main tiling figure (774, 8998,
# 922), it reads the table of firing counts per (document width, character count) written by
# harvest_width_tuning.py and makes
#   1. tuning curves: p(latent fires | count) for document widths 60, 120, 180, 240, 300, 360,
#      one panel per latent. Each curve pools the 11 widths W-5..W+5 (about 330 documents):
#      p = fires / tokens, both summed over those widths at the same count. Points with fewer
#      than MIN_TOKENS = 100 pooled tokens are dropped.
#   2. heatmaps: p(latent fires | count, width) in (count, width) coordinates and in
#      (count, characters remaining = width - count) coordinates. Cells with fewer than
#      MIN_CELL_TOKENS = 20 tokens are left blank.
# The harvest covers Project Gutenberg paragraphs wrapped with textwrap at every width
# 20-400, 30 documents per width, tokens from the third newline on, counts 10-400.
#
# Blog figures:
#   figures/tuning-curves-by-width-gemma-2-9b-layer11-l0118-774-8998-922.html
#   figures/width-count-heatmaps-gemma-2-9b-layer11-l0118-774-8998-922.png
#
# Inputs:
#   data/width_tuning/layer11_width_16k_l0_118/harvest.npz   from harvest_width_tuning.py
#   widgets/tuning-panel.js
#
# Outputs:
#   data/width_tuning/width-count-tuning.json                                  tuning-curve data
#   figures/tuning-curves-by-width-gemma-2-9b-layer11-l0118-774-8998-922.html  standalone widget
#   figures/width-count-heatmaps-gemma-2-9b-layer11-l0118-774-8998-922.png and .pdf
#
# Usage (from the repo root; CPU only, a few seconds):
#   uv run sae_tiling/fig_width_tuning.py

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "width_tuning" / "layer11_width_16k_l0_118" / "harvest.npz"
LATENTS = [774, 8998, 922]
CURVE_WIDTHS = [60, 120, 180, 240, 300, 360]
POOL = 5                 # each curve pools widths W-POOL..W+POOL
MIN_TOKENS = 100         # pooled tokens needed for a tuning-curve point
MIN_CELL_TOKENS = 20     # (width, count) heatmap cells with fewer tokens are left blank
MAX_W = 840
ids_str = "-".join(map(str, LATENTS))
(HERE / "figures").mkdir(exist_ok=True)

d = np.load(SRC)
widths = d["widths"]                      # 20..400
pos_counts = d["pos_counts"]              # (n_widths, 401) tokens per (width, count); column = count
cand_ids = list(d["cand_ids"])
counts = np.arange(pos_counts.shape[1])
fires = {lat: d["cand_fine"][cand_ids.index(lat)].astype(np.float64) for lat in LATENTS}  # (n_widths, 401)

# ---- tuning curves, pooled over width bands
curves = []
for lat in LATENTS:
    F = fires[lat]
    per_width = []
    for W in CURVE_WIDTHS:
        band = np.flatnonzero((widths >= W - POOL) & (widths <= W + POOL))
        n_c, f_c = pos_counts[band].sum(axis=0), F[band].sum(axis=0)
        per_width.append({
            "count": [[int(c), round(float(f_c[c] / n_c[c]), 4)] for c in counts if n_c[c] >= MIN_TOKENS],
        })
    curves.append({"latent": lat, "widths": per_width})
data = {"layer": int(d["layer"]), "sae": str(d["sae_id"]), "curve_widths": CURVE_WIDTHS, "pool": POOL, "latents": curves}
data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / "width_tuning" / "width-count-tuning.json").write_text(data_json)

panel_js = (HERE / "widgets" / "tuning-panel.js").read_text()
assert "</script" not in panel_js and "</script" not in data_json
fig_name = f"tuning-curves-by-width-gemma-2-9b-layer11-l0118-{ids_str}.html"
(HERE / "figures" / fig_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"wrote {fig_name} ({len(data_json) / 1e3:.0f} KB data)")

# ---- heatmaps: top row (count, width), bottom row (count, remaining), in the blog's
# sans-serif styling
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                            "pdf.fonttype": 42, "axes.edgecolor": "#bbbbbb", "xtick.color": "#888888",
                            "ytick.color": "#888888", "axes.labelcolor": "#555555", "font.size": 8})
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("white")
n = len(LATENTS)
fig, axes = plt.subplots(2, n, figsize=(6.6, 4.3), sharex=True, squeeze=False)
for j, lat in enumerate(LATENTS):
    p_wc = fires[lat] / np.maximum(pos_counts, 1)
    p_wc[pos_counts < MIN_CELL_TOKENS] = np.nan
    p_rc = np.full((widths[-1] + 1, len(counts)), np.nan)
    for wi, w in enumerate(widths):
        ok = counts <= w
        p_rc[w - counts[ok], ok] = p_wc[wi, ok]
    ax = axes[0, j]
    im = ax.imshow(p_wc, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                   extent=[counts[0] - 0.5, counts[-1] + 0.5, widths[0] - 0.5, widths[-1] + 0.5])
    ax.set_xlim(10, 400)
    ax.set_title(f"latent {lat}", fontsize=9, color="#222222")
    ax = axes[1, j]
    ax.imshow(p_rc, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
              extent=[counts[0] - 0.5, counts[-1] + 0.5, -0.5, widths[-1] + 0.5])
    ax.set_xlim(10, 400)
    ax.set_ylim(0, 390)
    ax.set_xlabel("character count")
    for ax in axes[:, j]:
        ax.tick_params(length=2, labelsize=7)
        if j:
            ax.set_yticklabels([])
axes[0, 0].set_ylabel("document width")
axes[1, 0].set_ylabel("characters remaining")
fig.subplots_adjust(left=0.08, right=0.88, bottom=0.1, top=0.94, wspace=0.08, hspace=0.12)
cax = fig.add_axes([0.905, 0.3, 0.015, 0.4])
cb = fig.colorbar(im, cax=cax)
cb.set_label("p(latent fires)", color="#555555")
cb.outline.set_edgecolor("#bbbbbb")
cb.ax.tick_params(length=2, labelsize=7)
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"width-count-heatmaps-gemma-2-9b-layer11-l0118-{ids_str}.{ext}", dpi=220)
print(f"wrote width-count-heatmaps-gemma-2-9b-layer11-l0118-{ids_str}.png/.pdf")
