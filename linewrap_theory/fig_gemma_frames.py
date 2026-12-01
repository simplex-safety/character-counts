# Interactive figure: Gemma-2-9B layer 10 (c, w) centroids and a sample of raw activations, in two
# frames side by side: the top three principal components of the raw activations (left) and the top
# three principal components of the centroids (right). Hovering a centroid rings it in both panels.
#
# Blog figure: figures/final_gemma_frames.html (figure 23, \label{fig:gemma-raw-vs-centroids})
#
# Inputs:
#   data/data_gemma_frames.json    from make_figure_data.py
#   widgets/pgviz.js, widgets/eric_color.js
# Output:
#   figures/final_gemma_frames.html    standalone figure, widget and data inlined
#
# Usage (from the repo root): uv run --project linewrap_theory linewrap_theory/fig_gemma_frames.py
# CPU only. Takes about a second.

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import final_widgets as W     # noqa: E402  (page shell)

if __name__ == "__main__":
    data = json.load(open(os.path.join(W.DATADIR, "data_gemma_frames.json")))
    W.page("final_gemma_frames.html", "Gemma-2-9B layer 10: raw PCs vs centroid PCs", W.GEMMA, data,
           default_layout="split", has_morph=False)
