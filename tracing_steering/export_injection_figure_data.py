# Export the numbers behind fig_newline_width_injection.py as data/newline_width_injection.json.
#
# Inputs: the outputs of Marmik Chaudhari's width-steer sweep, which is not in this repository:
# rows_L13.npz, rows_L10-14.npz and meta.json of its run on 256 English documents wrapped at width 90,
# and positions.json of its token-scope run (96 documents), placed under data/results/width_steer/.
# Intervention: g(w') - g(90) added in the rank-4 width subspace (alpha = 1) at newline tokens;
# P(newline) at every word-end token, binned by the true character count (bins of 3 characters, at
# least 10 reads per bin).
#
# Usage (from the repo root):  uv run tracing_steering/export_injection_figure_data.py

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS_DATA = HERE / "data" / "results" / "width_steer"
POS_JSON = WS_DATA / "positions.json"
OUT = HERE / "data" / "newline_width_injection.json"
BIN_W, NMIN = 3, 10


def binned(c, p, bin_w=BIN_W, nmin=NMIN):
    binof = (c // bin_w) * bin_w + bin_w / 2
    centers = np.array(sorted(set(binof)))
    m = np.array([p[binof == b].mean() if (binof == b).sum() >= nmin else np.nan for b in centers])
    ok = np.isfinite(m)
    return centers[ok].tolist(), m[ok].tolist()


def main():
    meta = json.loads((WS_DATA / "meta.json").read_text())
    doc = {"model": meta["model"], "recipient": f"English wrapped at width {meta['W_R']}, {meta['n_docs']} documents",
           "intervention": "g(w') - g(90) added in the rank-4 width subspace at newline tokens, alpha = 1",
           "w_grid": meta["w_grid"], "bin_w": BIN_W, "layersets": {}, "token_scopes": {}}
    for tag, label in (("L13", "single layer 13"), ("L10-14", "layers 10-14")):
        rows = np.load(WS_DATA / f"rows_{tag}.npz")
        c = rows["c"].astype(float)
        entry = {"label": label, "n_reads": int(len(c)), "curves": {}}
        x, m = binned(c, rows["clean"].astype(float))
        entry["clean"] = {"c": x, "p": m}
        for w in meta["w_grid"]:
            x, m = binned(c, rows[f"P_W{w}"].astype(float))
            entry["curves"][str(w)] = {"c": x, "p": m}
        doc["layersets"][tag] = entry
    pos = json.loads(POS_JSON.read_text())
    band = {r["scope_tag"]: r for r in pos["results"] if r["layers"] == list(range(10, 15))}
    names = {"nl[-0+0]": "all newline tokens", "nl_late[-0+0]": "newline tokens after line 3",
             "nl_early[-0+0]": "lock-in newline tokens (lines 1-3)", "content": "content tokens"}
    doc["token_scopes"] = {
        "n_docs": pos["n_docs"], "layers": "10-14",
        "fire_metric": "P(newline) on reads whose next word overflows the injected width 60 (within 12 chars)",
        "veto_metric": "P(newline) on reads whose next word overflows the true width 90 (within 12 chars)",
        "clean_fire": pos["clean"]["60"]["pnl_inj"], "clean_veto": pos["clean"]["60"]["pnl_wr"],
        "scopes": [{"scope": names[k], "fire_w60": band[k]["w60"]["pnl_inj"], "veto_w120": band[k]["w120"]["pnl_wr"]}
                   for k in names]}
    OUT.write_text(json.dumps(doc))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
