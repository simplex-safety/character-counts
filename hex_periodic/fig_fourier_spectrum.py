# Fourier spectrum of gemma-2-9b character-count centroids at one layer (default 12), hex vs
# prose, as a two-line SVG chart. The periodic peaks appear on hex strings but not on prose.
#
# Blog figure: figures/fourier-spectrum-hex-vs-prose-gemma-2-9b-layer12.html
#
# No model is run here. The centroids are the mean_activations saved by harvest_fourier.py:
#   hex    random hex digits, newline exactly every W characters
#   prose  Project Gutenberg paragraphs greedily wrapped to width W (lines <= W)
# W = 20..99, 20 sequences per width; centroids = mean residual activation over all
# tokens with character count c since line start, c = 12..75 (N = 64 counts, so the
# FFT bins k = 8, 16, 32 sit exactly on periods 8, 4, 2).
#
# Spectrum, per corpus (normalized Fourier power): center the 64 centroids across counts,
# divide by their Frobenius norm, take the FFT along the count axis of every residual-stream
# dimension, and sum |F_k|^2 over dimensions, for k = 1..32 (period 64/k characters). There
# is no 1/N factor: by Parseval the full N-bin spectrum sums to N = 64, so the plotted bins
# k = 1..32 sum to ~32 (bins k and N-k are equal; k = 32 appears once). The script asserts
# that this equals the power_norm array saved by harvest_fourier.py.
#
# Inputs:  data/fourier/{hex,prose}/google--gemma-2-9b/data.npz
#          (harvest_fourier.py --model gemma-2-9b --corpus hex, and --corpus prose)
# Outputs: data/fourier-spectrum-hex-vs-prose-gemma-2-9b-layer<L>.json   k, period, power per corpus
#          figures/fourier-spectrum-hex-vs-prose-gemma-2-9b-layer<L>.html   widget + data inline
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_fourier_spectrum.py [layer]   (default 12)
# CPU only, a few seconds.

import json
import sys
from pathlib import Path

import numpy as np

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "fourier" / "{corpus}" / "google--gemma-2-9b" / "data.npz"
MAX_W = 680

powers = {}
for corpus in ["hex", "prose"]:
    d = np.load(str(SRC).format(corpus=corpus))
    counts = d["counts"]
    assert counts.tolist() == list(range(12, 76))           # contiguous, N = 64
    X = d["mean_activations"][LAYER].astype(np.float64)     # (64 counts, d_model)
    X = X - X.mean(axis=0)
    X = X / np.linalg.norm(X)                               # Frobenius norm
    N = X.shape[0]
    F = np.fft.rfft(X, axis=0)                              # (33, d_model), k = 0..32
    power = (np.abs(F) ** 2).sum(axis=1)
    assert power[0] < 1e-12 and np.allclose(power, d["power_norm"][LAYER])
    powers[corpus] = power[1:]
    top = np.argsort(power)[::-1][:4]
    print(f"{corpus} layer {LAYER}: top bins " + ", ".join(f"k={k} (period {N / k:.1f}): {power[k]:.2f}" for k in top))

ks = np.arange(1, N // 2 + 1)
data = {"model": "google/gemma-2-9b", "layer": LAYER, "n_counts": N, "count_range": [12, 75],
        "k": ks.tolist(), "period": [round(N / k, 3) for k in ks],
        "series": [{"key": "hex", "label": "hex strings (exact-width lines)", "power": [round(v, 5) for v in powers["hex"]]},
                   {"key": "prose", "label": "prose (wrapped Gutenberg text)", "power": [round(v, 5) for v in powers["prose"]]}]}
json_name = f"fourier-spectrum-hex-vs-prose-gemma-2-9b-layer{LAYER}.json"
(HERE / "data" / json_name).write_text(json.dumps(data, separators=(",", ":")))

# standalone figure: the widget source and the data are spliced inline (no fetch); zero
# margins and no scrolling inside an embed
PANEL_JS = (HERE / "widgets" / "spectrum-panel.js").read_text()
data_json = (HERE / "data" / json_name).read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = f"fourier-spectrum-hex-vs-prose-gemma-2-9b-layer{LAYER}.html"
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
