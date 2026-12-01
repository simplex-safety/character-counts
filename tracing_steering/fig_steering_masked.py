# Width-conditioned count steering in Gemma-2-9B, with and without the read token's attention to
# newline tokens.
#
# What it does: two panels in the layout of the width-agnostic figure, plotted against the
# characters remaining on the injected line, r* = w* - c*, for the injected widths
# w* = 30, 60, 90, 120. Left: the additive layer 10-14 patch of run_count_steering.py, unmasked.
# Right: the same patch, but the query at the read position cannot attend to any newline token at
# any layer, while every other token is processed normally (prefill, then mask). The clean model
# is dash-dot; the dashed vertical line on the widest injection marks where its injected count
# reaches the documents' true width, (c*, w*) = (90, 120); the dotted line marks r* = 5, where the
# next word no longer fits. Reads whose next word is exactly 5 characters (n = 63).
#
# Blog figure: the appendix figure with the panels "no mask" and "read token blind to newline
#   tokens, all layers", figures/count_steer_remaining_exact_none_vs_rd_all.png (and .pdf)
#
# Input: data/count_steer_remaining_masked.json (variants "none" and "rd_all"), written by
#   export_steering_figure_data.py. The other variants in the file (mask from layer 1, 5, 10, 15,
#   20 or 30 on, the most recent newline only, every token blind to newlines) can be drawn with
#   --right <variant>; the README lists them.
# Outputs: figures/count_steer_remaining_exact_none_vs_rd_all.png and .pdf
#   (in general count_steer_remaining_<treat>_<left>_vs_<right>)
#
# Usage (from the repo root): uv run tracing_steering/fig_steering_masked.py
#   [--right rd_ge10] [--treat all] [--refs]
#
# CPU only; runs in a few seconds.

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as style  # noqa: E402

ELL = 5
TRUE_W = 90
DEFAULT_WIDTHS = [30, 60, 90, 120]
REF_GREY = "#8a8878"           # the true-width document curves
REF_R_MAX = 32                 # drawn over their last 32 characters only
CLEAN_GREY = "#9b9a90"         # the clean model
TITLES = {
    "none": "no mask",
    "rd_ge10": "read token blind to newline tokens, layers 10–41",
    "rd_ge15": "read token blind to newline tokens, layers 15–41",
    "rd_ge1": "read token blind to newline tokens, layers 1–41",
    "rd_ge5": "read token blind to newline tokens, layers 5–41",
    "rd_ge20": "read token blind to newline tokens, layers 20–41",
    "rd_ge30": "read token blind to newline tokens, layers 30–41",
    "rd_all": "read token blind to newline tokens, all layers",
    "rd_ge10_last": "read token blind to the most recent newline, layers 10–41",
    "rd_ge10_older": "read token blind to all but the most recent newline, layers 10–41",
    "gl_ge10": "no token attends to newline tokens, layers 10–41",
    "all": "no token attends to newline tokens, all layers",
}


def draw_panel(ax, V, widths, palette, show_legend, refs=False):
    inj_handles = []
    for W, color in zip(widths, palette):
        d = V["injected"].get(str(W))
        if d is None:
            continue
        h, = ax.plot(d["r_star"], d["p"], color=color, lw=2.0, solid_capstyle="round", label=str(W))
        inj_handles.append(h)
    ref_handles = []
    first = True
    for W in ((60, 90, 120) if refs else ()):
        d = V["true_width_docs"].get(str(W))
        if d is None:
            continue
        r = np.asarray(d["r"], float)
        pr = np.asarray(d["p"], float)
        keep = r <= REF_R_MAX
        h, = ax.plot(r[keep], pr[keep], color=REF_GREY, lw=1.2, ls=(0, (4, 2.2)),
                     label="true-width documents ($w$ = 60, 90, 120)")
        if first:
            ref_handles.append(h)
        first = False
    ref_handles.append(ax.axhline(V["clean"], color=CLEAN_GREY, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)),
                                  label="clean model"))
    if max(widths) > TRUE_W:
        W = max(widths)
        color = palette[widths.index(W)]
        ref_handles.append(ax.axvline(W - TRUE_W, color=color, lw=1.3, ls=(0, (5, 2.5)),
                                      label=f"$(c^*, w^*) = ({TRUE_W}, {W})$"))
    ref_handles.append(ax.axvline(ELL, color=style.INK, lw=0.9, ls=(0, (1.2, 1.6)),
                                  label=f"next word no longer fits ($r^* = {ELL}$)"))
    ax.axvline(0, color=style.MUTED, lw=0.9, ls=(0, (4, 2.2)))
    ax.set_xlim(72, -3)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(70, -1, -10))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    if show_legend:
        leg1 = ax.legend(inj_handles, [h.get_label() for h in inj_handles], title="injected width $w^*$",
                         loc="upper left", bbox_to_anchor=(0.01, 0.98), ncol=2, handlelength=2.2,
                         columnspacing=1.2, handletextpad=0.6, labelspacing=0.35, frameon=False,
                         title_fontsize=8.5, alignment="left")
        ax.add_artist(leg1)
    return ref_handles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="none")
    ap.add_argument("--right", default="rd_all")
    ap.add_argument("--treat", default="exact", choices=["exact", "all"])
    ap.add_argument("--widths", default=",".join(map(str, DEFAULT_WIDTHS)))
    ap.add_argument("--stem", default=None, help="output file stem (default from the variants)")
    ap.add_argument("--refs", action="store_true",
                    help="also draw the true-width document curves (they are in the width-agnostic figure)")
    args = ap.parse_args()
    widths = sorted(int(v) for v in args.widths.split(","))

    style.use()
    src = json.load(open(os.path.join(style.DATA, "count_steer_remaining_masked.json")))
    palette = plt.get_cmap("viridis")(np.linspace(0.0, 0.82, len(widths)))

    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, 3.4), sharey=True,
                             gridspec_kw={"wspace": 0.07})
    fig.subplots_adjust(left=0.085, right=0.995, top=0.9, bottom=0.2)
    for ax, tag, show_legend in zip(axes, (args.left, args.right), (True, False)):
        V = src["variants"][tag]["treatments"][args.treat]
        ref_handles = draw_panel(ax, V, widths, palette, show_legend, refs=args.refs)
        ax.set_title(TITLES.get(tag, src["variants"][tag]["description"]), loc="left", fontsize=9.5,
                     pad=6)
    axes[0].set_ylabel("$P$(newline)")
    axes[1].tick_params(labelleft=False)
    fig.supxlabel("characters remaining on the injected line, $r^* = w^* - c^*$", fontsize=9.5,
                  y=0.055)
    fig.legend(ref_handles, [h.get_label() for h in ref_handles], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=len(ref_handles), handlelength=2.6, columnspacing=1.6,
               handletextpad=0.6, frameon=False)
    stem = args.stem or f"count_steer_remaining_{args.treat}_{args.left}_vs_{args.right}"
    style.save(fig, stem)


if __name__ == "__main__":
    main()
