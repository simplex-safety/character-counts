# Max IoU of the best community against the reference set of latents that tile the
# character count manifold, as a function of the community-detection resolution, with
# one line per edge weight, at a fixed edge budget and co-activation checkpoint.
#
# Produces figures/leiden-core-3Medges-1000M-main.png (the blog figure comparing edge
# weights for Leiden community detection). For each resolution the line is the mean of
# max IoU over the seeds of the sweep and the shaded band is the min-max range over seeds.
#
# Inputs: data/sweeps/sweep_{metric}_{ckpt}{core-tag}[_leiden].json from sweep.py
# (cosine is decoder-based: sweep_cosine_decoder{core-tag}[_leiden].json). Each sweep
# file holds every edge budget that was run (3M and 100k for the Leiden sweeps); this
# script plots one budget.
# Output: figures/{algo}-core-{budget}edges-{ckpt}{out-suffix}.png
#
# Usage (run from the repo root):
#   uv run sae_clustering/fig_leiden_iou.py
#   uv run sae_clustering/fig_leiden_iou.py --budget 100000      # the 100k edge budget
#   uv run sae_clustering/fig_leiden_iou.py --metrics ising plm_paper plm_reg --out-suffix=-plm
#
# CPU only, a few seconds.

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--budget", type=int, default=3_000_000, help="edge budget to plot")
p.add_argument("--ckpt", default="1000M", help="co-occurrence checkpoint (cosine is ckpt-free)")
p.add_argument("--core-tag", default="_c10to150w160ref",
               help="out-tag of the sweeps against the reference set")
p.add_argument("--out-suffix", default="-main",
               help="suffix on the output filename")
p.add_argument("--metrics", nargs="+", default=["cosine", "pmi", "npmi", "jaccard", "ising"],
               help="which lines to draw, in legend order; also available: plm_paper plm_reg")
p.add_argument("--algo", choices=["louvain", "leiden"], default="leiden",
               help="which sweeps to read (leiden reads the _leiden files)")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
METRICS = args.metrics
# plm_* rows read fixed-ckpt PLM sweeps (plm_ising.py + sweep.py --metric plm);
# plm_paper is the released estimator of Bhalla et al. at its defaults, plm_reg is
# the same reference code with the L1 strength raised to bind at N=500k.
PLM_CKPT = {"plm_paper": "fit500k_alpha0.01", "plm_reg": "fit500k_alpha100.0"}
METRIC_LABEL = {"pmi": "PMI", "npmi": "NPMI", "jaccard": "Jaccard",
                "ising": "|J| (mean-field Ising)", "cosine": "decoder cosine",
                "plm_paper": "|J| PLM (Bhalla et al. code, α=0.01)",
                "plm_reg": "|J| PLM (α=100)"}
# categorical slots 1-5 (validated, adjacent-pairs, light surface) + purple for PLM
COLOR = {"pmi": "#2a78d6", "npmi": "#eb6834", "jaccard": "#1baf7a",
         "ising": "#eda100", "cosine": "#e87ba4",
         "plm_paper": "#7a52c7", "plm_reg": "#7a52c7"}
LINESTYLE = {"plm_paper": (0, (4, 2))}  # dashed; all others solid
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

# embedded at ~700px wide in a 16-17px body, so 4.6in wide means ~140px/in; 8pt labels
# / 7pt ticks land at ~13-15px, below the body text.
FS_LABEL, FS_TICK, FS_LEGEND, LW = 8, 7, 7.5, 1.8
fig, ax = plt.subplots(figsize=(4.6, 3.0))
fig.patch.set_facecolor("#ffffff")
ax.set_facecolor("#ffffff")

for metric in METRICS:
    if metric in PLM_CKPT:
        name, ckpt = "plm", PLM_CKPT[metric]
    else:
        name, ckpt = metric, "decoder" if metric == "cosine" else args.ckpt
    algo_suffix = "_leiden" if args.algo == "leiden" else ""
    f = HERE / "data" / "sweeps" / f"sweep_{name}_{ckpt}{args.core_tag}{algo_suffix}.json"
    if not f.exists():
        print(f"missing sweep for {metric}{args.core_tag} @ {args.ckpt}, skipping")
        continue
    d = json.load(open(f))
    recs = [r for r in d["records"] if r["edge_budget"] == args.budget]
    res = sorted({r["resolution"] for r in recs})
    by_res = {rr: [r["max_iou"] for r in recs if r["resolution"] == rr] for rr in res}
    mean = np.array([np.mean(by_res[rr]) for rr in res])
    lo = np.array([np.min(by_res[rr]) for rr in res])
    hi = np.array([np.max(by_res[rr]) for rr in res])
    ax.fill_between(res, lo, hi, color=COLOR[metric], alpha=0.15, linewidth=0)
    ax.plot(res, mean, color=COLOR[metric], linewidth=LW, label=METRIC_LABEL[metric],
            linestyle=LINESTYLE.get(metric, "-"))
ax.set_xscale("log")
ax.set_ylim(0, 1)
ax.grid(True, which="major", color=GRID, linewidth=0.6)
ax.tick_params(colors=MUTED, labelsize=FS_TICK)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(BASE)
ax.set_xlabel(f"{args.algo.capitalize()} resolution", fontsize=FS_LABEL, color=INK2)

ax.set_ylabel("max IoU with manually\nidentified set of latents", fontsize=FS_LABEL, color=INK2)
ax.legend(frameon=False, fontsize=FS_LEGEND, labelcolor=INK2, loc="upper left")
budget_label = f"{args.budget // 1_000_000}M" if args.budget >= 1_000_000 else f"{args.budget // 1000}k"
fig.tight_layout()
out = HERE / "figures"
out.mkdir(exist_ok=True)
out_path = out / f"{args.algo}-core-{budget_label}edges-{args.ckpt}{args.out_suffix}.png"
fig.savefig(out_path, dpi=400, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"saved {out_path}")
