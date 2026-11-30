# Fourier power heatmaps and periodic planes for three models (interactive). One column per model:
#   top:    the character-count centroids on exact-width hex documents at one layer, projected
#           onto the least-squares period-T plane, joined in count order, colored by count mod T
#   bottom: Fourier power of the centroids, layer x period, with the shown (layer, period) cell
#           outlined. Hovering a cell in the period-8 or period-4 column previews that plane;
#           clicking pins it.
# Cell shown on load: gemma-2-9b period 8 at layer 12 (set by hand: at its peak-power layer 18
# the ring's center drifts with count); gemma-4-31B period 8 and qwen3-8b period 4 at the layer
# with the most power at that period (32 and 17).
#
# Blog figure: figures/hex-fourier-heatmap-and-plane-gemma-2-9b-gemma-4-31b-qwen3-8b.html
#
# No model is run here. Data: the hex harvests of harvest_fourier.py -- hex lines of exactly W
# characters, W = 20..99, 20 sequences per width; centroids for counts 12-75 (64 counts, so
# periods 2/4/8/16 sit on FFT bins); power_norm = normalized Fourier power per (layer, bin).
# The heatmap shows the bins with period 2-16 (29 bins), in ascending period.
#
# Period-T plane, per layer: center the centroids, fit them by least squares to
# [cos(2 pi c / T), sin(2 pi c / T)], orthonormalize the two coefficient vectors (QR) with signs
# fixed so R has a positive diagonal (residue 0 near +x, counts counterclockwise, in every layer,
# so the polygon does not flip as you move between layers). Each layer's projection is divided by
# its max |coordinate| (the panes autoscale anyway) to keep the inline data small. The plane's share
# of centroid variance is printed for the default cells but not shown.
#
# Color scale: one scale for the three heatmaps, with its maximum set to the largest power at
# periods > 2.5 (period 2 is excluded from the maximum and saturates).
#
# Inputs:  data/fourier/hex/{google--gemma-2-9b, google--gemma-4-31B, Qwen--Qwen3-8B-Base}/data.npz
#          (harvest_fourier.py --corpus hex for gemma-2-9b, gemma-4-31B, qwen3-8b)
# Outputs: data/hex-fourier-heatmap-and-plane.json
#          figures/hex-fourier-heatmap-and-plane-gemma-2-9b-gemma-4-31b-qwen3-8b.html   widget + data inline
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_heatmap_and_plane.py
# CPU only, about a minute (a least-squares fit per model, layer and period).

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "fourier" / "hex" / "{model}" / "data.npz"
# (data dir, display name, default period, default layer; None = layer with the most power at that period)
MODELS = [("google--gemma-2-9b", "Gemma-2-9B", 8, 12),
          ("google--gemma-4-31B", "Gemma-4-31B", 8, None),
          ("Qwen--Qwen3-8B-Base", "Qwen3-8B", 4, None)]
PLANE_PERIODS = [8, 4]
PERIOD_MIN, PERIOD_MAX = 2.0, 16.0
MAX_W = 760

models = []
for mdir, name, T0, L0 in MODELS:
    d = np.load(str(SRC).format(model=mdir))
    counts = d["counts"].astype(float)
    assert counts.tolist() == list(range(12, 76))
    M = d["mean_activations"]                               # (n_layers, 64, d_model)
    n_layers = M.shape[0]

    # heatmap: bins with period in [2, 16], ascending period
    freqs, power = d["freqs"], d["power_norm"]
    k = np.arange(1, len(freqs))                            # skip DC
    periods = 64 / k
    keep = (periods >= PERIOD_MIN) & (periods <= PERIOD_MAX)
    k, periods = k[keep][::-1], periods[keep][::-1]
    P = power[:, k]                                         # (n_layers, n_bins)

    planes, fracs = {}, {}
    for T in PLANE_PERIODS:
        A = np.stack([np.cos(2 * np.pi * counts / T), np.sin(2 * np.pi * counts / T)], axis=1)
        proj, frac = [], []
        for L in range(n_layers):
            Xc = M[L].astype(np.float64)
            Xc = Xc - Xc.mean(axis=0)
            B = np.linalg.lstsq(A, Xc, rcond=None)[0]       # (2, d_model)
            Q, R = np.linalg.qr(B.T)
            Q = Q * np.sign(np.diag(R))                     # positive diagonal: Q[:, 0] along the cos vector
            Y = Xc @ Q
            frac.append(round(float((Y ** 2).sum() / (Xc ** 2).sum()), 4))
            proj.append(np.round(Y / np.abs(Y).max(), 3).tolist())
        planes[str(T)] = {"proj": proj}
        fracs[T] = frac

    col = int(np.argmin(np.abs(periods - T0)))
    L_default = int(P[:, col].argmax()) if L0 is None else L0
    print(f"{name}: {n_layers} layers, default period {T0} layer {L_default} "
          f"(power {P[L_default, col]:.2f}, plane holds {fracs[T0][L_default]:.1%} of variance)")
    models.append({"name": name, "n_layers": n_layers, "periods": [round(p, 4) for p in periods],
                   "power": np.round(P, 3).tolist(), "default": {"period": T0, "layer": L_default}, "planes": planes})

# shared color scale over the shown periods, excluding period 2 (gemma-4-31B's late-layer period-2
# band is ~2x brighter than anything else and would wash out the rest; period 2 saturates)
vmax = max(float(np.array(m["power"])[:, np.array(m["periods"]) > 2.5].max()) for m in models)
data = {"counts": list(range(12, 76)), "vmax": round(vmax, 3), "models": models}
json_name = "hex-fourier-heatmap-and-plane.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))
print(f"vmax {vmax:.2f}; data {len((HERE / 'data' / json_name).read_text()) / 1e3:.0f} KB")

# standalone figure: the widget source and the data are spliced inline (no fetch); zero
# margins and no scrolling inside an embed
PANEL_JS = (HERE / "widgets" / "heatmap-plane-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = "hex-fourier-heatmap-and-plane-gemma-2-9b-gemma-4-31b-qwen3-8b.html"
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"Wrote data/{json_name}, figures/{figure_name} in {HERE}")
