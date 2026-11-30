# Assemble the blog's 2x2 community point-cloud figure (The Pile / synthetic prose x
# projection onto the decoder subspace / reconstruction from the community's latents):
# figures/community-pointclouds-2x2-gemma-2-9b-layer11-l0118.html, a standalone HTML with
# the widget and data inlined.
#
# From data/gemma-2-9b-bhalla-projection-community.json it keeps, for the "selected"
# centering, PCs 1-3 of the "projection" and "reconstruction" panels, and the character
# count and token string per point (counts before a document's first newline are marked
# unknown = -1). No computation beyond rounding to 2 decimals happens here.
#
# Inputs:
#   data/gemma-2-9b-bhalla-projection-community.json     (project_community.py)
#   widgets/pointcloud-2x2-panel.js
# Outputs:
#   data/gemma-2-9b-pointcloud-2x2.json                  the slim figure data
#   figures/community-pointclouds-2x2-gemma-2-9b-layer11-l0118.html
#
# Usage (run from the repo root):
#   uv run sae_clustering/fig_pointclouds_2x2.py
#
# CPU only, about a second.

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = json.loads((HERE / "data" / "gemma-2-9b-bhalla-projection-community.json").read_text())

rows = [{"key": "pile", "label": "The Pile"}, {"key": "synthetic", "label": "Synthetic prose corpus"}]
cols = [{"key": "projection", "label": "Projection onto decoder subspace",
         "sub": "activations projected onto the span of the community's decoder directions, then PCA (Bhalla et al.)"},
        {"key": "reconstruction", "label": "Reconstruction from community latents",
         "sub": "SAE reconstruction using only the community's latents, then PCA (Engels et al.)"}]
panels, n_points = [], None
for r in rows:
    e = src["corpora"][r["key"]]
    r["count"] = [(-1 if pre else c) for c, pre in zip(e["count"], e["pre_newline"])]   # -1 = unknown
    r["token"] = e["token"]
    row = []
    for c in cols:
        C = e["centering"]["selected"]["coords"][c["key"]]
        row.append({"pos": [[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in C],
                    "evr": e["centering"]["selected"]["evr"][c["key"]][:3]})
    panels.append(row)
    n_points = len(r["count"]) if n_points is None else min(n_points, len(r["count"]))

data = {"model": src["model"], "layer": src["layer"], "sae": src["sae"], "set": src["set"],
        "rows": rows, "cols": cols, "panels": panels, "n_points": n_points, "count_max": 160}
(HERE / "data" / "gemma-2-9b-pointcloud-2x2.json").write_text(json.dumps(data, separators=(",", ":")))

panel_js = (HERE / "widgets" / "pointcloud-2x2-panel.js").read_text()
data_json = json.dumps(data, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in data_json
FONT = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap">'
name = f"community-pointclouds-2x2-gemma-2-9b-layer{src['layer']}-l0118.html"
(HERE / "figures" / name).write_text(f"""<!doctype html><meta charset="utf-8">
{FONT}
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:1000px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"wrote data/gemma-2-9b-pointcloud-2x2.json ({(HERE / 'data' / 'gemma-2-9b-pointcloud-2x2.json').stat().st_size / 1e6:.2f} MB), figures/{name}")
