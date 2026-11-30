# Is the periodic structure specific to hex? Fourier power (layer x period) of the character-count
# centroids for Gemma-2-9B, Gemma-4-31B and Qwen3-8B, on exact-width hex documents (top row) and on
# prose (bottom row: Project Gutenberg paragraphs greedily wrapped to width W, so lines are <= W).
# Both corpora: widths 20-99 (20 documents per width), counts 12-75 (64 counts, so periods 2/4/8/16
# fall on FFT bins); power_norm = power per (layer, period) after normalizing each layer's centered
# centroid matrix by its Frobenius norm. Periods 2-16 are shown.
#
# Color scale: one scale for all six panels, with its maximum set to the largest value at periods
# > 2.5 over the six panels (Gemma-4-31B's hex period-2 band saturates). Each prose panel is annotated
# with its own maximum over the plotted periods, since on this scale prose is nearly black.
#
# Blog figure (appendix): figures/fourier-heatmaps-hex-vs-prose-gemma-2-9b-gemma-4-31b-qwen3-8b.png (and .pdf)
#
# Inputs:  data/fourier/{hex,prose}/<org--model>/data.npz for the three models
#          (harvest_fourier.py --corpus hex | prose, models gemma-2-9b, gemma-4-31B, qwen3-8b)
# Outputs: figures/fourier-heatmaps-hex-vs-prose-gemma-2-9b-gemma-4-31b-qwen3-8b.pdf/.png
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_heatmaps_hex_vs_prose.py
# CPU only, a few seconds.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

HERE = Path(__file__).resolve().parent
MODELS = [("google--gemma-2-9b", "Gemma-2-9B"), ("google--gemma-4-31B", "Gemma-4-31B"), ("Qwen--Qwen3-8B-Base", "Qwen3-8B")]
CORPORA = [("hex", "Hex"), ("prose", "Prose")]
PERIOD_MIN, PERIOD_MAX = 2.0, 16.0

matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                            "pdf.fonttype": 42})

panels = {}
for corpus, _ in CORPORA:
    for mdir, _ in MODELS:
        z = np.load(HERE / "data" / "fourier" / corpus / mdir / "data.npz")
        freqs, power = z["freqs"], z["power_norm"]
        mask = freqs > 0
        periods, P = 1.0 / freqs[mask], power[:, mask]
        order = np.argsort(periods); periods, P = periods[order], P[:, order]
        keep = (periods >= PERIOD_MIN) & (periods <= PERIOD_MAX)
        panels[corpus, mdir] = (periods[keep], P[:, keep])
vmax = max(P[:, periods > 2.5].max() for periods, P in panels.values())
print(f"shared vmax {vmax:.2f}")

# layout (inches)
FW = 5.5
LAB_W, X0 = 0.2, 0.5
PW, PH = 1.38, 1.0
GX, GY = 0.2, 0.3
Y_BOT, TOP = 0.32, 0.2
FH = Y_BOT + 2 * PH + GY + TOP
fig = plt.figure(figsize=(FW, FH))
frac = lambda x, y, w, h: [x / FW, y / FH, w / FW, h / FH]

for r, (corpus, clabel) in enumerate(CORPORA):
    y0 = FH - TOP - (r + 1) * PH - r * GY
    fig.text(0.08 / FW, (y0 + PH / 2) / FH, clabel, fontsize=8, fontweight="bold", ha="center", va="center", rotation=90)
    for c, (mdir, name) in enumerate(MODELS):
        periods, P = panels[corpus, mdir]
        n_layers = P.shape[0]
        ax = fig.add_axes(frac(X0 + c * (PW + GX), y0, PW, PH))
        pcm = ax.pcolormesh(np.arange(len(periods) + 1) - 0.5, np.arange(n_layers + 1) - 0.5, P, cmap="magma",
                            shading="auto", vmin=0, vmax=vmax, rasterized=True)   # rasterized: vector cells show seams in PDF viewers
        tick_i = [k for k, pr in enumerate(periods) if abs(pr - round(pr)) < 1e-6 and round(pr) in (2, 4, 8, 16)]
        ax.set_xticks(tick_i); ax.set_xticklabels([str(int(round(periods[k]))) for k in tick_i])
        ax.set_yticks(range(0, n_layers, 10))
        ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        if r == 0:
            ax.set_title(f"{name}", fontsize=7, pad=2.5)
        if c == 0:
            ax.set_ylabel("layer", fontsize=6, labelpad=1)
        if r == len(CORPORA) - 1:
            ax.set_xlabel("period (characters)", fontsize=6, labelpad=1.5)
        if corpus == "prose":
            k, j = np.unravel_index(P.argmax(), P.shape)
            ax.text(0.03, 0.96, f"max {P.max():.1f} (period {periods[j]:.0f}, layer {k})", transform=ax.transAxes,
                    fontsize=5, color="white", ha="left", va="top")
        for s_ in ax.spines.values(): s_.set_linewidth(0.5)

x_cb = X0 + 3 * PW + 2 * GX + 0.1
cax = fig.add_axes(frac(x_cb, Y_BOT + 0.25 * PH, 0.07, 2 * PH + GY - 0.5 * PH))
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
out = HERE / "figures" / "fourier-heatmaps-hex-vs-prose-gemma-2-9b-gemma-4-31b-qwen3-8b"
fig.savefig(out.with_suffix(".pdf"), bbox_inches=crop, dpi=300, transparent=True)   # transparent: empty areas may overlap text in LaTeX
fig.savefig(out.with_suffix(".png"), bbox_inches=crop, dpi=300)
print(f"wrote {out}.pdf/.png ({crop.width:.2f} x {crop.height:.2f} in)")
