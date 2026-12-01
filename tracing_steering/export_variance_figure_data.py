# Write data/variance_explained_by_layer_corrected.json: the numbers of the variance figure, with the
# count-preserving null recomputed exactly, in the Plotly-trace layout of the original interactive
# figure (fig_variance_explained.py draws it).
#
#   Observed           between-group share of the (c, k) cell-mean variance, full residual space
#                      (variance_by_grouping.py projects onto a rank-384 basis first; the two differ by <= 0.01)
#   Permutation null   99th percentile, labels shuffled over all cells, full space (permutation_null.py)
#   Count-preserving   99th percentile of the exact token-level shuffle within each count (harvest_token_nulls.py),
#                      as a share of the OBSERVED total.  Omitted on the count panel, where the shuffle is
#                      an exact no-op and the threshold equals the observed curve.
#   Remaining-         the mirror: 99th percentile of the exact token-level shuffle among cells with the
#   preserving         same characters remaining k - c (harvest_token_nulls.py --pool rem), share of the observed
#                      total.  Omitted on the remaining panel, where it equals the observed curve.
# Layers 0..41 are hidden_states streams 1..42 (stream 42 is after the final RMSNorm, as in the blog
# figure).  Curves are means over the 5 half-samples of variance_by_grouping.py; the observed band is
# +/- 1 s.d. over halves.
#
# Usage (from the repo root):  uv run tracing_steering/export_variance_figure_data.py

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "variance_explained_by_layer_corrected.json"
PANELS = [  # grouping, export title, axis key, observed colour, annotation (x, y)
    ("count", "Character count c", "x", "#2a78d6", (0.22, 1.0)),
    ("width", "Line width k", "x2", "#4a3aa7", (0.78, 1.0)),
    ("rem", "Chars remaining k − c", "x3", "#e34948", (0.22, 0.45)),
    ("sanity", "k + c (sanity variable)", "x4", "#1baf7a", (0.78, 0.45)),
]
C_PERM, C_CP, C_RP = "#898781", "#6da7ec", "#d9822b"


def main():
    pf = np.load(HERE / "data" / "results" / "perm_null_full.npz")
    tk = np.load(HERE / "data" / "results" / "token_nulls.npz")
    tr = np.load(HERE / "data" / "results" / "token_nulls_rem.npz")
    G = list(pf["groupings"])
    s_pf, s_tk = list(pf["streams"]), list(tk["streams"])
    layers = list(range(42))
    rows_pf = [s_pf.index(str(L + 1)) for L in layers]
    rows_tk = [s_tk.index(str(L + 1)) for L in layers]
    s_tr = list(tr["streams"])
    rows_tr = [s_tr.index(str(L + 1)) for L in layers]
    assert np.all(np.isfinite(tr["thr_obsnorm"][rows_tr])), "token_nulls_rem.npz incomplete"
    assert np.abs(tr["obs"][rows_tr] - tk["obs"][rows_tk]).max() < 1e-6
    assert np.all(np.isfinite(tk["thr_obsnorm"][rows_tk])), "token_nulls.npz incomplete"
    # the two computations of the full-space observed value must agree
    dmax = np.abs(pf["obs"][rows_pf] - tk["obs"][rows_tk]).max()
    assert dmax < 1e-6, f"observed mismatch between scripts: {dmax}"

    data, ann = [], []
    for g, title, ax, col, (ax_x, ax_y) in PANELS:
        gi = G.index(g)
        obs = pf["obs"][rows_pf, gi]                                  # (42, halves)
        m, s = obs.mean(1), obs.std(1)
        yax = "y" + ax[1:]
        r, gg, b = (int(col[i:i + 2], 16) for i in (1, 3, 5))
        data.append({"type": "scatter", "x": layers + layers[::-1],
                     "y": (m + s).tolist() + (m - s)[::-1].tolist(), "fill": "toself",
                     "fillcolor": f"rgba({r},{gg},{b},0.14)", "line": {"width": 0},
                     "xaxis": ax, "yaxis": yax, "showlegend": False, "hoverinfo": "skip"})
        data.append({"type": "scatter", "name": "Observed", "x": layers, "y": m.tolist(),
                     "line": {"color": col, "width": 3.0}, "xaxis": ax, "yaxis": yax})
        data.append({"type": "scatter", "name": "Permutation null, 99th pct", "x": layers,
                     "y": pf["thr"][rows_pf, gi].mean(1).tolist(),
                     "line": {"color": C_PERM, "width": 1.7, "dash": "dash"},
                     "xaxis": ax, "yaxis": yax})
        if g != "count":
            data.append({"type": "scatter", "name": "Count-preserving null, 99th pct",
                         "x": layers, "y": tk["thr_obsnorm"][rows_tk, gi].mean(1).tolist(),
                         "line": {"color": C_CP, "width": 1.7, "dash": "dot"},
                         "xaxis": ax, "yaxis": yax})
        if g != "rem":
            data.append({"type": "scatter", "name": "Remaining-preserving null, 99th pct",
                         "x": layers, "y": tr["thr_obsnorm"][rows_tr, gi].mean(1).tolist(),
                         "line": {"color": C_RP, "width": 1.7, "dash": "dashdot"},
                         "xaxis": ax, "yaxis": yax})
        ann.append({"text": title, "x": ax_x, "y": ax_y, "xref": "paper", "yref": "paper",
                    "showarrow": False})
    doc = {"data": data, "layout": {"annotations": ann},
           "meta": {"model": "google/gemma-2-9b",
                    "source": "tracing_steering/permutation_null.py and tracing_steering/harvest_token_nulls.py (data/results/perm_null_full.npz, token_nulls.npz, token_nulls_rem.npz)",
                    "count_preserving_null": "exact token-level shuffle within each character count, "
                    "cell sizes fixed; 1000 draws per half; share of the observed total",
                    "remaining_preserving_null": "exact token-level shuffle within each value of "
                    "k - c, cell sizes fixed; 1000 draws per half; share of the observed total",
                    "omitted": "count-preserving null on the count panel and remaining-preserving "
                    "null on the remaining panel (each identical to observed there)",
                    "last_layer": "layer 41 = hidden_states[42], after the final RMSNorm"}}
    OUT.write_text(json.dumps(doc))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
