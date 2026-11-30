# Assemble the blog figure of tuning curves by set membership (community only / in both
# sets / reference set only) for the best Leiden community and the reference set:
# figures/louvain-vs-manual-tuning-columns-gemma-2-9b-layer11-l0118.html, a standalone
# HTML with the widget and the data inlined. No computation happens here.
#
# Inputs:
#   data/gemma-2-9b-tiling-sets.json      (tiling_sets.py; run it first if the JSON is stale)
#   widgets/tuning-columns-panel.js
# Output: figures/louvain-vs-manual-tuning-columns-gemma-2-9b-layer11-l0118.html
#
# Usage (run from the repo root):
#   uv run sae_clustering/fig_tuning_columns.py
#
# CPU only, under a second.

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "data" / "gemma-2-9b-tiling-sets.json").read_text())
panel_js = (HERE / "widgets" / "tuning-columns-panel.js").read_text()
data_json = json.dumps(data, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in data_json

# Embedded as an iframe whose height is set to the content height, so the page itself
# must never scroll and capture the reader's wheel; overflow:hidden guards against
# subpixel overflow.
name = f"louvain-vs-manual-tuning-columns-gemma-2-9b-layer{data['layer']}-l0118.html"
(HERE / "figures" / name).write_text(f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
""")
print(f"wrote figures/{name}")
