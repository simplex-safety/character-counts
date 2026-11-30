# Are the periodic planes of the hex character-count representation orthogonal to the prose
# character-count representation? Gemma-2-9B, every layer.
#   planes  period-8 and period-4 planes: least-squares cos/sin fit (no intercept) to the centered
#           hex centroids (counts 12-75, widths 20-99), orthonormalized by QR
#   prose   centroids of the synthetic prose corpus (Gutenberg, widths 20-160, counts 10-150); the
#           prose "subspace" is the span of their top-10 PCs at that layer
# (a) share of each plane inside the prose subspace: ||V U^T||_F^2 / dim V (mean squared cosine of the
#     principal angles). A random plane has 10/3584 in expectation.
# (b) share of the prose centroids' variance (across character counts) that lies in each plane; baseline =
#     mean over 20 random planes per layer (numpy default_rng(0)).
# Layers 0-10 are shaded: the periodic signal is weak there.
#
# Blog figure (appendix): figures/periodic-planes-prose-overlap-gemma-2-9b.png (and .pdf).
# The printed per-layer values are the numbers quoted with the figure.
#
# Inputs:  data/fourier/hex/google--gemma-2-9b/data.npz
#          (harvest_fourier.py --model gemma-2-9b --corpus hex)
#          ../prose_character_count/data/gemma-2-9b-centroids-c10to150-w160.npz
#          (prose_character_count/harvest_centroids.py)
# Outputs: figures/periodic-planes-prose-overlap-gemma-2-9b.pdf/.png
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_prose_overlap.py
# CPU only, about a minute.

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
K_PROSE = 10
EMERGE = 10.5   # shade layers 0-10

hz = np.load(HERE / "data" / "fourier" / "hex" / "google--gemma-2-9b" / "data.npz")
hex_centroids, t = hz["mean_activations"].astype(np.float64), hz["counts"].astype(float)   # (42, 64, 3584)
pz = np.load(HERE.parent / "prose_character_count" / "data" / "gemma-2-9b-centroids-c10to150-w160.npz")
prose_centroids = (pz["sums"].sum(0)[:, 10:151] / pz["counts"].sum(0)[None, 10:151, None]).astype(np.float64)  # (42, 141, 3584)
n_layers, d_model = hex_centroids.shape[0], hex_centroids.shape[2]
rng = np.random.default_rng(0)

in_prose = {"period8": [], "period4": []}
prose_var = {"period8": [], "period4": [], "random": []}
for L in range(n_layers):
    Hc = hex_centroids[L] - hex_centroids[L].mean(axis=0)
    Pc = prose_centroids[L] - prose_centroids[L].mean(axis=0)
    U = np.linalg.svd(Pc, full_matrices=False)[2][:K_PROSE]     # prose subspace (top-10 PCs)
    total = (Pc ** 2).sum()
    for name, P in [("period8", 8), ("period4", 4)]:
        A = np.stack([np.cos(2 * np.pi * t / P), np.sin(2 * np.pi * t / P)], axis=1)
        B, *_ = np.linalg.lstsq(A, Hc, rcond=None)
        V = np.linalg.qr(B.T)[0].T                                  # the period-P plane, orthonormal (2, d)
        in_prose[name].append((np.linalg.norm(V @ U.T) ** 2) / 2)
        prose_var[name].append((np.linalg.norm(Pc @ V.T) ** 2) / total)
    rand = [np.linalg.qr(rng.standard_normal((d_model, 2)))[0].T for _ in range(20)]
    prose_var["random"].append(np.mean([(np.linalg.norm(Pc @ V.T) ** 2) / total for V in rand]))

INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
BLUE, AQUA = "#2a78d6", "#1baf7a"
matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                            "axes.edgecolor": "#c3c2b7", "xtick.color": "#52514e", "ytick.color": "#52514e"})

layers = np.arange(n_layers)
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95))
panels = [
    (axes[0], in_prose, 100 * K_PROSE / d_model, "share of plane inside\nprose subspace (%)", "(a)"),
    (axes[1], prose_var, None, "share of prose centroid\nvariance in plane (%)", "(b)"),
]
for ax, series, baseline, ylabel, tag in panels:
    for name, label, color in [("period8", "period-8 plane", BLUE), ("period4", "period-4 plane", AQUA)]:
        y = 100 * np.array(series[name])
        ax.plot(layers, y, color=color, lw=1.1, label=label)
    rand_y = np.full(n_layers, baseline) if baseline is not None else 100 * np.array(series["random"])
    ax.plot(layers, rand_y, color=MUTED, lw=1.0, ls="--", label="random plane")
    # layers before the periodic code appears (period-8 Fourier power rises from ~layer 8, period 4 at 11):
    # the cos/sin fit there has little periodic structure to find
    ax.axvspan(0, EMERGE, color="#f1f0ec", lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_xlim(0, n_layers - 1); ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("layer", fontsize=7, labelpad=1.5)
    ax.set_ylabel(ylabel, fontsize=6.8, labelpad=1.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="y", which="major", color=GRID, lw=0.5, zorder=0)
    ax.tick_params(labelsize=6.2, length=2, width=0.6, pad=1.2)
    ax.text(-0.3, 1.04, tag, transform=ax.transAxes, fontsize=8, va="bottom")
axes[0].text(4.8, 0.14, "weak periodic\nsignal", transform=axes[0].get_xaxis_transform(), fontsize=5.6,
             color="#52514e", ha="center", va="bottom")
axes[0].legend(loc="upper right", fontsize=5.8, frameon=False, handlelength=1.6, labelspacing=0.25)
fig.tight_layout(pad=0.3, w_pad=2.0)

(HERE / "figures").mkdir(exist_ok=True)
out = HERE / "figures" / "periodic-planes-prose-overlap-gemma-2-9b"
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=300)
print(f"wrote {out}.pdf/.png")
for L in [6, 8, 10, 11, 12, 20, 30, 41]:
    print(f"layer {L:2d}: in-prose p8 {100*in_prose['period8'][L]:.2f}% p4 {100*in_prose['period4'][L]:.2f}% | "
          f"prose var p8 {100*prose_var['period8'][L]:.2f}% p4 {100*prose_var['period4'][L]:.2f}% random {100*prose_var['random'][L]:.3f}%")
