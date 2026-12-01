# Layer 10 of prep_gemma_frames.py's output, reduced to what figure 23 draws: the top three coordinates of the
# (c, w) centroids and of the raw sample in both PCA frames (cen|raw: the centroids in the raw activations'
# frame; cen|cen; raw|raw; raw|cen), the labels (centroids: c, w, count, U - L; raw sample: c, w, L, U, line),
# each frame's explained-variance ratios, and each projection's share of its set's variance in the top three.
# The raw sample is thinned to 15,000 points, the same points in both frames. Condition eric2 (line >= 2,
# c >= 10).
#
# Blog figure built from the output: figure 23 (make_figure_data.py, fig_gemma_frames.py).
#
# Inputs: data/raw_vs_centroid_data.json (prep_gemma_frames.py), or a page that inlines it, given as the argument.
# Output: data/cache_gemma_l10_frames.npz
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/extract_gemma_frames.py [input]
# CPU, seconds.
import base64
import json
import os
import sys
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "raw_vs_centroid_data.json")  # prep_gemma_frames.py; a page that inlines it also works
LAYER = "10"
RAW_CAP = 15000

h = open(SRC, encoding="utf-8", errors="replace").read()
if SRC.endswith(".json"):        # prep_gemma_frames.py's output
    D = json.loads(h)
else:                             # a page that inlines it as window.EMBEDDED_DATA
    m = re.search(r'window\.EMBEDDED_DATA\s*=\s*JSON\.parse\(', h)
    s = h[m.end():]
    i = 1
    buf = []
    while True:
        ch = s[i]
        if ch == "\\":
            buf.append(s[i:i + 2]); i += 2
        elif ch == '"':
            break
        else:
            buf.append(ch); i += 1
    D = json.loads(json.loads('"' + "".join(buf) + '"'))
K = D["K"]
COND = "eric2"
L = D["L"][LAYER] if LAYER in D["L"] else D["L"][f"{COND}|{LAYER}"]
S = D["sets"] if "cen" in D["sets"] else D["sets"][COND]


def proj(key, nd=3):
    pv = L["proj"][key]
    a = np.frombuffer(base64.b64decode(pv["p"]), np.int16).astype(np.float64)
    return (a.reshape(-1, K) * pv["scale"])[:, :nd], pv


cen = S["cen"]["meta"]
raw = S["raw"]["meta"]
nraw = len(raw["c"])
stride = max(1, int(np.ceil(nraw / RAW_CAP)))
sel = np.arange(0, nraw, stride)

out = {}
for key in ["cen|raw", "cen|cen", "raw|raw", "raw|cen"]:
    X, pv = proj(key)
    tag = key.replace("|", "_")
    out[f"X_{tag}"] = (X[sel] if key.startswith("raw") else X).astype(np.float32)
    out[f"cum3_{tag}"] = np.float32(pv["cum"][2] if isinstance(pv["cum"], list) else pv["cum"])
    print(f"{key:8s} share[:3]={[round(x,4) for x in pv['share'][:3]]} cum3={pv['cum'][2]:.4f}")
for fr in ["raw", "cen"]:
    evr = L["frames"][fr]["evr"] if "frames" in L else L["proj"][f"{fr}|{fr}"]["share"]
    out[f"evr3_{fr}"] = np.float32(sum(evr[:3]))
    print(f"frame {fr}: evr[:3]={[round(x,4) for x in evr[:3]]} sum3={sum(evr[:3]):.4f}")

np.savez(
    os.path.join(HERE, "data", "cache_gemma_l10_frames.npz"),
    cen_c=np.array(cen["c"], np.uint8), cen_w=np.array(cen["w"], np.uint8),
    cen_n=np.array(cen["n"], np.int32), cen_G=np.array(cen["G"], np.float32),
    raw_c=np.array(raw["c"], np.uint8)[sel], raw_w=np.array(raw["w"], np.uint8)[sel],
    raw_L=np.array(raw["L"], np.uint8)[sel], raw_U=np.array(raw["U"], np.uint8)[sel],
    raw_line=np.array(raw["line"], np.uint8)[sel],
    tot_var_raw=np.float32(L.get("tot_var_raw", np.nan)), tot_var_cen=np.float32(L.get("tot_var_centroids", np.nan)),
    **out,
)
print(f"cen {len(cen['c'])} · raw {len(sel)}/{nraw} · wrote cache_gemma_l10_frames.npz "
      f"({os.path.getsize(os.path.join(HERE, 'data', 'cache_gemma_l10_frames.npz'))/1e6:.2f} MB)")
