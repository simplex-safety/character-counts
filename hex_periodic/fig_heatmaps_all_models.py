# Fourier power of the character-count centroids on exact-width hex documents, layer x period, for
# 12 models. One row per family (Gemma 2, Gemma 4, Qwen3, other), model size increasing left to right.
# Same quantity and axes as the heatmaps of fig_heatmap_and_plane.py: counts 12-75 (64 counts, so
# periods 2/4/8/16 fall on FFT bins), power_norm = power per (layer, period) after normalizing each
# layer's centered centroid matrix by its Frobenius norm, so values are comparable across layers and
# models. Periods 2-16 are shown. The layer axis of each panel spans that model's depth (panels have
# equal height).
#
# Color scale: one scale for all 12 panels, with its maximum set to the largest value at periods > 2.5
# over the 12 panels; the period-2 column saturates in Gemma-2-27B, Gemma-4-31B and Qwen3-14B
# (colorbar arrow).
#
# Blog figure (appendix): figures/hex-fourier-heatmaps-all-models.png (and .pdf)
#
# Inputs:  data/fourier/hex/<org--model>/data.npz for the 12 models in ROWS (widths 20-99, 20
#          sequences per width; harvest_fourier.py --corpus hex, or harvest_fourier_all.py)
# Outputs: figures/hex-fourier-heatmaps-all-models.pdf/.png
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_heatmaps_all_models.py
# CPU only, a few seconds.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
ROWS = [   # (family label, [(data dir, panel title), ...]) -- size increasing left to right
    ("Gemma 2", [("google--gemma-2-2b", "Gemma-2-2B"), ("google--gemma-2-9b", "Gemma-2-9B"), ("google--gemma-2-27b", "Gemma-2-27B")]),
    ("Gemma 4", [("google--gemma-4-E2B", "Gemma-4-E2B"), ("google--gemma-4-E4B", "Gemma-4-E4B"), ("google--gemma-4-31B", "Gemma-4-31B")]),
    ("Qwen3", [("Qwen--Qwen3-4B-Base", "Qwen3-4B"), ("Qwen--Qwen3-8B-Base", "Qwen3-8B"), ("Qwen--Qwen3-14B-Base", "Qwen3-14B")]),
    ("Other", [("openai-community--gpt2", "GPT-2"), ("EleutherAI--pythia-410m", "Pythia-410M"), ("meta-llama--Llama-3.1-8B", "Llama-3.1-8B")]),
]
PERIOD_MIN, PERIOD_MAX = 2.0, 16.0

matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                            "pdf.fonttype": 42})

# load every model; keep periods 2-16 (DC excluded), ascending
panels = {}
for _, models in ROWS:
    for mdir, name in models:
        z = np.load(HERE / "data" / "fourier" / "hex" / mdir / "data.npz")
        freqs, power = z["freqs"], z["power_norm"]
        mask = freqs > 0
        periods, P = 1.0 / freqs[mask], power[:, mask]
        order = np.argsort(periods); periods, P = periods[order], P[:, order]
        keep = (periods >= PERIOD_MIN) & (periods <= PERIOD_MAX)
        panels[mdir] = (periods[keep], P[:, keep])
vmax = max(P[:, periods > 2.5].max() for periods, P in panels.values())
print(f"shared vmax {vmax:.2f} (largest power at periods > 2)")

# layout (inches)
FW = 5.5
LAB_W = 0.2                  # family label column (rotated text)
X0 = LAB_W + 0.3             # first panel's left edge (room for layer ticks + label)
PW, PH = 1.3, 0.78           # panel size
GX, GY = 0.22, 0.3           # gaps (GY includes the panel title)
CB_GAP, CB_W = 0.1, 0.07
Y_BOT = 0.32                 # room for the bottom row's period axis label
FH = Y_BOT + len(ROWS) * PH + (len(ROWS) - 1) * GY + 0.2
fig = plt.figure(figsize=(FW, FH))
frac = lambda x, y, w, h: [x / FW, y / FH, w / FW, h / FH]

for r, (family, models) in enumerate(ROWS):
    y0 = FH - 0.2 - (r + 1) * PH - r * GY
    fig.text(0.08 / FW, (y0 + PH / 2) / FH, family, fontsize=8, fontweight="bold", ha="center", va="center", rotation=90)
    for c, (mdir, name) in enumerate(models):
        periods, P = panels[mdir]
        n_layers = P.shape[0]
        ax = fig.add_axes(frac(X0 + c * (PW + GX), y0, PW, PH))
        pcm = ax.pcolormesh(np.arange(len(periods) + 1) - 0.5, np.arange(n_layers + 1) - 0.5, P, cmap="magma",
                            shading="auto", vmin=0, vmax=vmax, rasterized=True)   # rasterized: vector cells show seams in PDF viewers
        tick_i = [k for k, pr in enumerate(periods) if abs(pr - round(pr)) < 1e-6 and round(pr) in (2, 4, 8, 16)]
        ax.set_xticks(tick_i); ax.set_xticklabels([str(int(round(periods[k]))) for k in tick_i])
        step = 10 if n_layers > 20 else 5
        ax.set_yticks(range(0, n_layers, step))
        ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        ax.set_title(f"{name} ({n_layers} layers)", fontsize=6.5, pad=2)
        if c == 0:
            ax.set_ylabel("layer", fontsize=6, labelpad=1)
        if r == len(ROWS) - 1:
            ax.set_xlabel("period (characters)", fontsize=6, labelpad=1.5)
        for s_ in ax.spines.values(): s_.set_linewidth(0.5)

x_cb = X0 + 3 * PW + 2 * GX + CB_GAP
cax = fig.add_axes(frac(x_cb, Y_BOT + 0.3 * PH, CB_W, FH - 0.2 - Y_BOT - 0.6 * PH))
cb = fig.colorbar(pcm, cax=cax, extend="max", extendfrac=0.03)
cb.set_label("normalized power", fontsize=6.5, labelpad=2); cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)

# crop to ink
fig.canvas.draw()
rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]; H, W = rgb.shape[:2]
ink = (rgb < 250).any(-1); rr, cc = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
pad = 0.03
crop = Bbox([[cc.min() / W * FW - pad, (1 - (rr.max() + 1) / H) * FH - pad], [(cc.max() + 1) / W * FW + pad, (1 - rr.min() / H) * FH + pad]])
(HERE / "figures").mkdir(exist_ok=True)
out = HERE / "figures" / "hex-fourier-heatmaps-all-models"
fig.savefig(out.with_suffix(".pdf"), bbox_inches=crop, dpi=300, transparent=True)   # transparent: empty areas may overlap text in LaTeX
fig.savefig(out.with_suffix(".png"), bbox_inches=crop, dpi=300)
print(f"wrote {out}.pdf/.png ({crop.width:.2f} x {crop.height:.2f} in)")
