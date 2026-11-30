# How the variance of Gemma-2-9B's character-count centroids is spread over principal
# components at each layer.
#
# What it does: reads the per-layer eigenvalues of the centred centroid covariance
# (counts 10-150, widths 20-160; 140 eigenvalues per layer), normalises them by their
# sum at each layer, and draws one stacked bar per layer with the fraction of centroid
# variance in PC 1, PC 2, PC 3, PCs 4-6 and PCs 7+. Layers 11-14 are marked.
#
# Blog figure: the appendix figure on centroid variance by principal component,
#   figures/centroid-variance-by-pc-gemma-2-9b-c10to150-w160.png (and .pdf)
#
# Input: data/centroid-spectrum-gemma-2-9b-c10to150-w160.json, written by
#   harvest_centroids.py.
# Outputs: figures/centroid-variance-by-pc-gemma-2-9b-c10to150-w160.png and .pdf
#
# Usage (from the repo root): uv run prose_character_count/fig_variance_by_pc.py
#
# CPU only; runs in a few seconds.

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "data" / "centroid-spectrum-gemma-2-9b-c10to150-w160.json"))
sig = np.array(d["signal_eigenvalues"])    # (42 layers, 140) eigenvalues of the centroid covariance
n_layers = sig.shape[0]
layers = np.arange(n_layers)
frac = sig / sig.sum(1, keepdims=True)

BANDS = [("PC 1", frac[:, 0], "#104281"), ("PC 2", frac[:, 1], "#256abf"), ("PC 3", frac[:, 2], "#3987e5"),
         ("PCs 4–6", frac[:, 3:6].sum(1), "#86b6ef"), ("PCs 7+", frac[:, 6:].sum(1), "#e4e3dc")]
HIGHLIGHT_INK = "#b36b12"

matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                            "axes.edgecolor": "#c3c2b7", "xtick.color": "#52514e", "ytick.color": "#52514e"})

fig, ax = plt.subplots(figsize=(5.5, 2.0))
bottom = np.zeros(n_layers)
for label, y, color in BANDS:
    ax.bar(layers, y, bottom=bottom, width=0.86, color=color, lw=0, label=label)
    bottom += y
ax.set_xlim(-0.8, n_layers - 0.2); ax.set_ylim(0, 1)
ax.set_xticks([0, 5, 11, 14, 20, 25, 30, 35, 41])
for t in ax.get_xticklabels():
    if t.get_text() in ("11", "14"):
        t.set_color(HIGHLIGHT_INK)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
ax.set_xlabel("layer", fontsize=8, labelpad=1.5)
ax.set_ylabel("fraction of centroid variance", fontsize=8, labelpad=2)
ax.tick_params(labelsize=7, length=2, width=0.6, pad=1.2)
ax.annotate("", xy=(10.6, 1.025), xytext=(14.4, 1.025), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-", color=HIGHLIGHT_INK, lw=0.9), annotation_clip=False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, frameon=False, handlelength=1.2,
          handletextpad=0.4, labelspacing=0.35, borderaxespad=0.2)

fig.tight_layout(pad=0.3)
out = HERE / "figures" / "centroid-variance-by-pc-gemma-2-9b-c10to150-w160"
fig.savefig(f"{out}.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(f"Wrote {out}.pdf/.png")
