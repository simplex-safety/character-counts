# Fourier power of Gemma-2-9B's character-count centroids, layer x period, on three synthetic
# corpora of random characters side by side: digits, hex, and letters tokenized one character
# per token. Shared color scale.
#
# Blog figure (appendix): figures/fourier-heatmaps-digits-hex-letters-gemma-2-9b.html
#
# No model is run here. Data: the harvests of harvest_fourier.py for gemma-2-9b. Every corpus
# has lines of exactly W random characters, W = 20..99, 20 sequences of 30 lines per width, the
# whole sequence in one case (lower or upper); sequences are cut at 2,048 tokens:
#   digits     0-9; gemma-2 tokenizes each digit as its own token
#   hex        0-9 a-f; canonical tokenization (some tokens span several characters)
#   letters1t  a-z, forced to one token per letter (a non-canonical tokenization), so that
#              letters have the same one-character-per-token alignment as digits
# Centroids for counts 12-75 (64 counts, so periods 2/4/8/16 sit on FFT bins), tokens from the
# third newline on (line 4 onward); power_norm = per layer, centroids centered across counts and
# divided by their Frobenius norm, FFT along counts, |F|^2 summed over d_model. The figure shows
# the bins with period 2-16, in ascending period.
#
# Color scale: one scale for the three panels, with its maximum set to the largest power over
# all shown cells of the three panels, period 2 included (no cap).
#
# Inputs:  data/fourier/{digits,hex,letters1t}/google--gemma-2-9b/data.npz
#          (harvest_fourier.py --model gemma-2-9b --corpus digits | hex | letters1t)
# Outputs: data/fourier-heatmaps-digits-hex-letters.json
#          figures/fourier-heatmaps-digits-hex-letters-gemma-2-9b.html   widget + data inline
#
# Usage (from the repo root):
#   uv run hex_periodic/fig_heatmaps_digits_hex_letters.py
# CPU only, a few seconds.

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "data" / "fourier" / "{corpus}" / "google--gemma-2-9b" / "data.npz"
PANELS = [("digits", "Digits", "random 0–9, one token per digit"),
          ("hex", "Hex", "random 0–9 and a–f"),
          ("letters1t", "Letters", "random a–z, one token per letter")]
PERIOD_MIN, PERIOD_MAX = 2.0, 16.0
MAX_W = 840

panels = []
for corpus, name, sub in PANELS:
    d = np.load(str(SRC).format(corpus=corpus))
    assert d["counts"].tolist() == list(range(12, 76))
    power = d["power_norm"]                                 # (n_layers, 33 bins)
    k = np.arange(1, power.shape[1])                        # skip DC
    periods = 64 / k
    keep = (periods >= PERIOD_MIN) & (periods <= PERIOD_MAX)
    k, periods = k[keep][::-1], periods[keep][::-1]
    P = power[:, k]
    L, b = np.unravel_index(P.argmax(), P.shape)
    print(f"{name}: max power {P.max():.2f} (period {periods[b]:.1f}, layer {L})")
    panels.append({"name": name, "sub": sub, "n_layers": int(P.shape[0]),
                   "periods": [round(p, 4) for p in periods], "power": np.round(P, 3).tolist()})

vmax = max(float(np.max(p["power"])) for p in panels)
data = {"vmax": round(vmax, 3), "panels": panels}
json_name = "fourier-heatmaps-digits-hex-letters.json"
data_json = json.dumps(data, separators=(",", ":"))
(HERE / "data" / json_name).write_text(data_json)

# standalone figure: the widget source and the data are spliced inline (no fetch); zero
# margins and no scrolling inside an embed
PANEL_JS = (HERE / "widgets" / "heatmap-panel.js").read_text()
assert "</script" not in PANEL_JS and "</script" not in data_json
figure_name = "fourier-heatmaps-digits-hex-letters-gemma-2-9b.html"
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / figure_name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:{MAX_W}px;margin:0 auto"></figure>
<script type="module">
{PANEL_JS}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"vmax {vmax:.2f}; wrote data/{json_name}, figures/{figure_name} in {HERE}")
