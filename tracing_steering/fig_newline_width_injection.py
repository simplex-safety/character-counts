# Counterfactual widths injected at the newline tokens of width-90 documents in Gemma-2-9B.
#
# What it does: g(w*) - g(90), the difference of two width centroids at newline tokens, is added
# in the rank-4 width subspace (alpha = 1) at every newline token of 256 width-90 documents, and
# P(newline) is read at every word-end token, against the true character count c (bins of 3
# characters with at least 10 reads), for the injected widths w* = 50, 60, 70, 80 (narrow: the
# break should move to c = w*) and 120 (wide: the break at 90 should be suppressed). Left: a
# single layer (13). Right: layers 10-14 together, with a dotted line in the colour of each
# narrow injection at c = w*. The unpatched model is dash-dot; the documents' true width is
# dotted black. The token-scope numbers in the source (which patched tokens carry the effect)
# are not drawn.
#
# Blog figure: the appendix figure "Newline-token width injections in 256 width-90 documents",
#   figures/newline_width_injection.png (and .pdf)
#
# Input: data/newline_width_injection.json (README, "Setup as implemented", "Width injection at
#   newline tokens")
# Outputs: figures/newline_width_injection.png and .pdf
#
# Usage (from the repo root): uv run tracing_steering/fig_newline_width_injection.py
#
# CPU only; runs in a few seconds.

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as style  # noqa: E402

TRUE_W = 90
SHOW_W = [50, 60, 70, 80, 120]
CLEAN_GREY = "#9b9a90"


def main():
    style.use()
    src = json.load(open(os.path.join(style.DATA, "newline_width_injection.json")))
    palette = dict(zip(SHOW_W, plt.get_cmap("viridis")(np.linspace(0.0, 0.82, len(SHOW_W)))))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, 3.3), sharey=True,
                                   gridspec_kw={"wspace": 0.07, "left": 0.085, "right": 0.995,
                                                "top": 0.9, "bottom": 0.16})

    inj_handles = []
    for ax, tag in zip((ax1, ax2), ("L13", "L10-14")):
        E = src["layersets"][tag]
        ax.plot(E["clean"]["c"], E["clean"]["p"], color=CLEAN_GREY, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)))
        for w in SHOW_W:
            d = E["curves"][str(w)]
            h, = ax.plot(d["c"], d["p"], color=palette[w], lw=2.0, solid_capstyle="round", label=str(w))
            if ax is ax1:
                inj_handles.append(h)
        ax.axvline(TRUE_W, color=style.INK, lw=0.9, ls=(0, (1.2, 1.6)))
        if tag == "L10-14":            # where each narrow injection should break, c = w*
            for w in SHOW_W:
                if w < TRUE_W:
                    ax.axvline(w, color=palette[w], lw=0.9, ls=(0, (1.2, 1.6)))
        ax.set_xlim(18, 93)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(range(20, 91, 10))
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(E["label"], loc="left", fontsize=9.5, pad=6)
        ax.set_xlabel("character count $c$")
    ax1.set_ylabel("$P$(newline)")
    ax2.tick_params(labelleft=False)
    leg1 = ax1.legend(inj_handles, [h.get_label() for h in inj_handles], title="injected width $w^*$",
                      loc="upper left", bbox_to_anchor=(0.01, 0.98), ncol=2, handlelength=2.2,
                      columnspacing=1.2, handletextpad=0.6, labelspacing=0.35, frameon=False,
                      title_fontsize=8.5, alignment="left")
    ax1.add_artist(leg1)
    ref_handles = [Line2D([], [], color=CLEAN_GREY, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)), label="no patch"),
                   Line2D([], [], color=style.INK, lw=0.9, ls=(0, (1.2, 1.6)),
                          label=f"documents' true width, $c = {TRUE_W}$")]
    ax2.legend(ref_handles, [h.get_label() for h in ref_handles], loc="upper left",
               bbox_to_anchor=(0.01, 0.98), handlelength=2.6, handletextpad=0.6, labelspacing=0.35,
               frameon=False)

    style.save(fig, "newline_width_injection")


if __name__ == "__main__":
    main()
