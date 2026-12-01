# Export the curves of run_count_steering.py as the small JSON behind fig_steering_masked.py and
# fig_steering_width_agnostic.py: only the numbers the figures draw.
#
# Per variant (data/results/<tag>/): for the "exact" treatment (reads whose next word is exactly ELL
# characters) the P(newline) curve of every injected width against r* = w* - c* (native points,
# c* < w*), the clean value, and the true-width reference curves (w = 60, 90, 120, same mask)
# against their own w - c.  Also the all-reads treatment.
#
# Usage (from the repo root):  uv run tracing_steering/export_steering_figure_data.py [--tags none,rd_all,...]
# Writes: tracing_steering/data/count_steer_remaining_masked.json

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "data" / "results"
OUT = HERE / "data" / "count_steer_remaining_masked.json"
ELL = 5
BIN_W = 3

DESCRIPTIONS = {
    "none": "no mask (reproduction of the blog run)",
    "rd_ge10": "read token cannot attend to newline tokens at layers 10-41 (context unmasked)",
    "rd_ge15": "read token cannot attend to newline tokens at layers 15-41 (context unmasked)",
    "rd_ge1": "read token cannot attend to newline tokens at layers 1-41 (context unmasked)",
    "rd_ge5": "read token cannot attend to newline tokens at layers 5-41 (context unmasked)",
    "rd_ge20": "read token cannot attend to newline tokens at layers 20-41 (context unmasked)",
    "rd_ge30": "read token cannot attend to newline tokens at layers 30-41 (context unmasked)",
    "rd_all": "read token cannot attend to newline tokens at any layer (context unmasked)",
    "rd_ge10_last": "read token cannot attend to the most recent newline token, layers 10-41",
    "rd_ge10_older": "read token cannot attend to newline tokens other than the most recent, layers 10-41",
    "gl_ge10": "no token attends to newline tokens at layers 10-41",
    "gl_ge15": "no token attends to newline tokens at layers 15-41",
    "all": "no token attends to newline tokens at any layer",
}


def binned(c, p, bin_w=BIN_W, nmin=10):
    binof = (c // bin_w) * bin_w + bin_w / 2
    centers = np.array(sorted(set(binof)))
    m = np.array([p[binof == b].mean() if (binof == b).sum() >= nmin else np.nan for b in centers])
    ok = np.isfinite(m)
    return centers[ok].tolist(), m[ok].tolist()


def variant(tag):
    d = RES / tag
    rows = np.load(d / "rows_L10-14.npz")
    refs = np.load(d / "refs_rows.npz") if (d / "refs_rows.npz").exists() else None
    meta = json.loads((d / "meta.json").read_text())
    c = rows["c"].astype(float)
    ell = rows["ell"]
    out = {"description": DESCRIPTIONS.get(tag, tag), "mask_layers": meta.get("mask_layers", []),
           "mask_scope": meta.get("mask_scope", "all"), "mask_newlines": meta.get("mask_newlines", "all"),
           "treatments": {}}
    for treat, sel in (("exact", ell == ELL), ("all", np.ones(len(ell), bool))):
        T = {"n_reads": int(sel.sum()), "clean": float(np.mean(rows["clean"][sel])),
             "injected": {}, "true_width_docs": {}}
        for key in sorted(k for k in rows.files if k.startswith("P_W")):
            W = int(key[3:])
            P = rows[key][:, sel]
            keep = (~rows[f"spliced_W{W}"]) & (c <= W - 1)
            m = np.nanmean(P[keep], axis=1)
            ok = np.isfinite(m)
            T["injected"][str(W)] = {"c_star": c[keep][ok].tolist(),
                                     "r_star": (W - c[keep][ok]).tolist(),
                                     "p": m[ok].tolist()}
        for arm in ("pooled", "random", "random_nm"):
            if f"P_{arm}" in rows.files:
                m = np.nanmean(rows[f"P_{arm}"][:, sel], axis=1)
                ok = np.isfinite(m)
                T[arm] = {"c_star": c[ok].tolist(), "p": m[ok].tolist()}
        if refs is not None:
            for W in (60, 90, 120):
                if f"W{W}_c" not in refs.files:
                    continue
                rsel = (refs[f"W{W}_ell"] == ELL) if treat == "exact" else np.ones(len(refs[f"W{W}_c"]), bool)
                x, m = binned(refs[f"W{W}_c"].astype(float)[rsel], refs[f"W{W}_p"].astype(float)[rsel])
                T["true_width_docs"][str(W)] = {"c": x, "r": [W - v for v in x], "p": m,
                                                "n_reads": int(rsel.sum())}
        out["treatments"][treat] = T
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="none,rd_all,rd_ge1,rd_ge5,rd_ge10,rd_ge15,rd_ge20,rd_ge30,rd_ge10_last,rd_ge10_older,gl_ge10,gl_ge15,all")
    args = ap.parse_args()
    tags = [t for t in args.tags.split(",") if (RES / t / "rows_L10-14.npz").exists()]
    doc = {"model": "Gemma-2-9b", "recipient": "English wrapped at width 90, 96 documents, 288 reads",
           "patch": "additive, alpha = 1, rank-8 sheet subspace, layers 10-14, last 3 content tokens",
           "ell": ELL, "bin_w_refs": BIN_W,
           "source": "tracing_steering/run_count_steering.py (data/results/<tag>/rows_L10-14.npz, refs_rows.npz)",
           "variants": {t: variant(t) for t in tags}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB) with variants {tags}")


if __name__ == "__main__":
    main()
