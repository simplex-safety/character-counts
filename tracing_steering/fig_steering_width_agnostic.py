# Width-agnostic versus width-conditioned count steering in Gemma-2-9B.
#
# What it does: plots P(newline) at the read token against the injected count c* for the
# additive layer 10-14 patch of run_count_steering.py, unmasked: the width-conditioned states
# mu(c* | w*) for w* = 60, 90, 120; the width-agnostic centroid mu-bar(c*), the count centroid
# averaged over all line widths (the intervention of Gurnee et al.); and a random direction with
# the norm of the width-agnostic patch. Documents read at their true width (w = 60, 90, 120) are
# dashed in the colour of the matching injected width, over their last 32 characters; the
# documents' true width (c* = 90) is dotted. The clean model sits at P = 0.008 on these reads
# (0.007 on all 288) and is not drawn. Reads whose next word is exactly 5 characters (n = 63);
# --treat all uses every read (n = 288).
#
# Blog figure: the appendix figure "Width-agnostic count steering fires only at the document's
#   true width", figures/count_steer_width_agnostic.png (and .pdf)
#
# Input: data/count_steer_remaining_masked.json (variant "none"), written by
#   export_steering_figure_data.py
# Outputs: figures/count_steer_width_agnostic.png and .pdf (--treat all: ..._all)
#
# Usage (from the repo root): uv run tracing_steering/fig_steering_width_agnostic.py [--treat all]
#
# CPU only; runs in a few seconds.

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_style as style  # noqa: E402

TRUE_W = 90
WIDTHS = [60, 90, 120]
ALL_WIDTHS = [30, 60, 90, 120]           # the palette of fig_steering_masked.py is indexed by this list
REF_GREY = "#8a8878"
POOLED = "#c2622e"
RANDOM = "#6d6a5f"
REF_R_MAX = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treat", default="exact", choices=["exact", "all"])
    ap.add_argument("--variant", default="none")
    args = ap.parse_args()

    style.use()
    src = json.load(open(os.path.join(style.DATA, "count_steer_remaining_masked.json")))
    V = src["variants"][args.variant]["treatments"][args.treat]
    palette = dict(zip(ALL_WIDTHS, plt.get_cmap("viridis")(np.linspace(0.0, 0.82, len(ALL_WIDTHS)))))

    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH_IN, 4.0))
    cond_handles = []
    for W in WIDTHS:
        d = V["injected"][str(W)]
        h, = ax.plot(d["c_star"], d["p"], color=palette[W], lw=2.0, solid_capstyle="round", label=str(W))
        cond_handles.append(h)
    other_handles = []
    d = V["pooled"]
    h, = ax.plot(d["c_star"], d["p"], color=POOLED, lw=2.0, solid_capstyle="round",
                 label="width-agnostic $\\bar{\\mu}(c^*)$")
    other_handles.append(h)
    rnd = V.get("random_nm") or V.get("random")
    h, = ax.plot(rnd["c_star"], rnd["p"], color=RANDOM, lw=1.6, ls=(0, (4, 2)),
                 label="random, same norm")
    other_handles.append(h)

    ref_handles = []
    first = True
    for W in (60, 90, 120):
        d = V["true_width_docs"].get(str(W))
        if d is None:
            continue
        c = np.asarray(d["c"], float)
        p = np.asarray(d["p"], float)
        keep = c >= W - REF_R_MAX
        h, = ax.plot(c[keep], p[keep], color=palette[W], lw=1.2, ls=(0, (4, 2.2)),
                     label="documents at their true width $w$ (dashed)")
        if first:
            ref_handles.append(Line2D([], [], color=REF_GREY, lw=1.2, ls=(0, (4, 2.2)),
                                      label=h.get_label()))
        first = False
    ref_handles.append(ax.axvline(TRUE_W, color=style.INK, lw=0.9, ls=(0, (1.2, 1.6)),
                                  label=f"documents' true width, $c^* = {TRUE_W}$"))

    ax.set_xlim(18, 133)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(range(20, 131, 10))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("injected count $c^*$")
    ax.set_ylabel("$P$(newline)")
    # the injected states in one row above the axes (the corner is not empty here: the w* = 60
    # curve climbs through it), the references in one row below
    blank = Line2D([], [], color="none", label="$w^*$ =")
    top_handles = [blank] + cond_handles + other_handles
    fig.subplots_adjust(top=0.9)
    fig.legend(top_handles, [h.get_label() for h in top_handles], loc="lower center",
               bbox_to_anchor=(0.5, 0.91), ncol=len(top_handles), handlelength=1.8, columnspacing=1.0,
               handletextpad=0.5, frameon=False)
    fig.legend(ref_handles, [h.get_label() for h in ref_handles], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=2.8, columnspacing=2.0,
               handletextpad=0.7, frameon=False)
    style.save(fig, "count_steer_width_agnostic" + ("" if args.treat == "exact" else "_all"))


if __name__ == "__main__":
    main()
