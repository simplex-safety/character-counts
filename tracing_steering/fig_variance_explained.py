# Fraction of centroid variance between group means, by layer, in Gemma-2-9B.
#
# What it does: four panels, one per grouping of the (w, c) cell means (character count c, line
# width w, characters remaining w - c, and w + c as a sanity variable). Each panel shows the
# observed between-group share of the cell-mean variance against the 99th percentiles of three
# nulls: a full permutation of the labels over cells (dashed), an exact token-level shuffle
# within each character count (count-preserving, dotted; omitted on the count panel, where it
# equals the observed curve) and its mirror within each value of w - c (remaining-preserving,
# dash-dot; omitted on the remaining panel). Curves are means over 5 half-samples of the
# passages; the +-1 s.d. band of the observed curve is left out unless PAPER_BANDS=1.
#
# Blog figure: the appendix figure "Fraction of centroid variance that lies between group means,
#   by layer", figures/variance_explained_by_layer.png (and .pdf). The PNG is saved at 220 dpi,
#   the resolution of the post's file.
#
# Input: data/variance_explained_by_layer_corrected.json, written by
#   export_variance_figure_data.py (README, "Setup as implemented", "Variance decomposition").
#   The export names the width k; the figure writes it w.
# Outputs: figures/variance_explained_by_layer.png and .pdf
#
# Usage (from the repo root): uv run tracing_steering/fig_variance_explained.py
#
# CPU only; runs in a few seconds.

import json
import os
import sys

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as style  # noqa: E402

MODEL = "Gemma-2-9B"
SOURCE = "variance_explained_by_layer_corrected.json"
PANEL_ORDER = ["x", "x2", "x3", "x4"]          # top-left, top-right, bottom-left, bottom-right
TITLES = {
    "Character count c": "character count $c$",
    "Line width k": "line width $w$",
    "Chars remaining k − c": "chars remaining $w - c$",
    "k + c (sanity variable)": "$w + c$ (sanity variable)",
}


def main():
    style.use()
    fig_json = json.load(open(os.path.join(style.DATA, SOURCE)))
    data, layout = fig_json["data"], fig_json["layout"]

    # panel titles come from the export's annotations, matched to the subplot domains
    titles = {}
    for ann in layout.get("annotations", []):
        left = ann["x"] < 0.5
        top = ann["y"] > 0.5
        titles[("x" if left else "x2") if top else ("x3" if left else "x4")] = ann["text"]

    fig, axes = plt.subplots(2, 2, figsize=(style.TEXT_WIDTH_IN, 5.0), sharex=True, sharey=True)
    axes = axes.ravel()
    for k, ax in zip(PANEL_ORDER, axes):
        traces = [t for t in data if (t.get("xaxis") or "x") == k]
        for t in traces:
            if t.get("fill") == "toself" and style.BANDS:
                x, lo, hi = style.band(t)
                ax.fill_between(x, lo, hi, color=style.rgba(t["fillcolor"]), lw=0)
        for t in traces:
            if t.get("fill") == "toself":
                continue
            ls = "-"
            lw = 1.9
            if t["line"].get("dash") == "dash":
                ls, lw = (0, (4, 2.2)), 1.3
            elif t["line"].get("dash") == "dot":
                ls, lw = (0, (1.2, 1.6)), 1.4
            elif t["line"].get("dash") == "dashdot":
                ls, lw = (0, (5, 1.6, 1.2, 1.6)), 1.4
            ax.plot(t["x"], t["y"], color=t["line"]["color"], lw=lw, ls=ls, label=t["name"])
        raw = titles.get(k, "")
        ax.set_title(TITLES.get(raw, raw), fontsize=9, pad=4)
        ax.set_xlim(0, 41)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(range(0, 42, 6))
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for ax in axes[2:]:
        ax.set_xlabel("layer")
    for ax in axes[::2]:
        ax.set_ylabel("variance explained")

    # one legend for the figure; the observed line's colour varies by panel, so it is shown neutrally
    perm = next(t for t in data if t.get("name", "").startswith("Permutation"))
    cp = next(t for t in data if t.get("name", "").startswith("Count-preserving"))
    rp = next(t for t in data if t.get("name", "").startswith("Remaining-preserving"))
    observed = mlines.Line2D([], [], color="#333333", lw=1.9)
    if style.BANDS:
        observed = (mpatches.Patch(color=(0.2, 0.2, 0.2, 0.14), lw=0), observed)
    handles = [
        observed,
        mlines.Line2D([], [], color=perm["line"]["color"], lw=1.3, ls=(0, (4, 2.2))),
        mlines.Line2D([], [], color=cp["line"]["color"], lw=1.4, ls=(0, (1.2, 1.6))),
        mlines.Line2D([], [], color=rp["line"]["color"], lw=1.4, ls=(0, (5, 1.6, 1.2, 1.6))),
    ]
    labels = ["observed (between-group share" + (", with band)" if style.BANDS else ")"),
              "permutation null, 99th percentile",
              "count-preserving null, 99th percentile",
              "remaining-preserving null, 99th percentile"]
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01),
               handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, columnspacing=1.8, handletextpad=0.7)
    fig.text(0.995, 0.995, MODEL, ha="right", va="top", fontsize=8.2, color=style.MUTED)
    fig.tight_layout(rect=(0, 0.095, 1, 0.985), h_pad=1.6, w_pad=1.4)
    style.save(fig, "variance_explained_by_layer", dpi=220)


if __name__ == "__main__":
    main()
