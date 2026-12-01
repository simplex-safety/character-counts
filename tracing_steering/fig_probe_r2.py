# Held-out probe R^2 by layer in Gemma-2-9B.
#
# What it does: draws the held-out R^2 of four linear probes on the residual stream after every
# block (layers 0-41): character count c, line width w, characters remaining w - c on tokens
# with w - c < 40, and characters remaining on all tokens (w - c < 150). The lines are means
# over 5 passage-level train/test splits; the +-1 s.d. bands in the source are left out unless
# PAPER_BANDS=1.
#
# Blog figure: the appendix figure "Held-out probe R^2 by layer in Gemma-2-9B",
#   figures/probe_r2_by_layer.png (and .pdf)
#
# Input: data/probe_r2_by_layer.json, the traces of the interactive figure written by the probe
#   pipeline (README, "Setup as implemented", "Linear probes"). The export names the width k;
#   the figure writes it w.
# Outputs: figures/probe_r2_by_layer.png and .pdf
#
# Usage (from the repo root): uv run tracing_steering/fig_probe_r2.py
#
# CPU only; runs in a few seconds.

import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as style  # noqa: E402

MODEL = "Gemma-2-9B"
LABELS = {
    "Character count c": "character count $c$",
    "Line width k": "line width $w$",
    "Chars remaining (k − c < 40)": "chars remaining ($w - c < 40$)",
    "Chars remaining (k − c < 150)": "chars remaining ($w - c < 150$)",
}


def main():
    style.use()
    fig_json = json.load(open(os.path.join(style.DATA, "probe_r2_by_layer.json")))
    data = fig_json["data"]

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for i in range(0, len(data), 2):
        band, line = data[i], data[i + 1]
        color = line["line"]["color"]
        dashed = line["line"].get("dash") == "dash"
        if style.BANDS:
            x, lo, hi = style.band(band)
            ax.fill_between(x, lo, hi, color=style.rgba(band["fillcolor"]), lw=0)
        ax.plot(line["x"], line["y"], color=color, lw=1.6 if dashed else 1.9,
                ls=(0, (4, 2.2)) if dashed else "-", label=LABELS.get(line["name"], line["name"]))

    ax.set_xlabel("layer")
    ax.set_ylabel("held-out $R^2$")
    ax.set_xlim(0, 41)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(range(0, 42, 6))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.text(0.99, 0.97, MODEL, transform=ax.transAxes,
            ha="right", va="top", fontsize=8.2, color=style.MUTED)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), ncol=1, handletextpad=0.6, labelspacing=0.35)
    style.save(fig, "probe_r2_by_layer")


if __name__ == "__main__":
    main()
