# Two point sets in two PCA frames, for each harvested layer: the raw activations of harvest_gemma_raw.py and
# the (c, w) centroids of harvest_gemma_cw.py (the two shards merged; cells with at least 32 positions in each
# shard), under the same position rule. Each set is centred on its own mean, and its top K = 10 PCs at that layer
# are its frame. Stored for each set in each frame: the coordinates on the K frame PCs (int16, with a scale) and
# the share of the set's variance along each of them; and per layer, the principal cosines between the two top-K
# subspaces and the share of one set's variance inside the other's top-k subspace (k = 3, 10, 50, 200). Point
# labels are stored once per condition.
#
# Conditions: eric2 (line >= 2, c >= 10; data/raw_L<layer>.npz, and data/gemma_cw_harvest/ for layers 10-17 or
# data/gemma_cw_harvest_early/ for layers 2-8), the figures' rule; full (every position;
# data/raw_full_L<layer>.npz and data/gemma_cw_harvest_full/). A condition or layer whose inputs are missing is
# skipped.
#
# Blog figure built from the output: figure 23 (extract_gemma_frames.py, fig_gemma_frames.py).
#
# Inputs: the outputs of harvest_gemma_raw.py and harvest_gemma_cw.py (above).
# Output: data/raw_vs_centroid_data.json
#
# Usage (from the repo root), as run for figure 23 (the original run also prepared layer 15):
#   uv run linewrap_theory/prep_gemma_frames.py 10
# CPU; runtime not recorded.
import json, base64, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent / "data"; K = 10
LAYERS = [int(a) for a in sys.argv[1:]] or [2, 4, 6, 8, 10, 15]
# centroid harvests per condition: the eric2 layers 2-8 are in data/gemma_cw_harvest_early, 10-17 in data/gemma_cw_harvest
CONDS = {"eric2": dict(harvest={**{l: H / "gemma_cw_harvest_early" for l in (2, 4, 6, 8)}, **{l: H / "gemma_cw_harvest" for l in range(10, 18)}},
                       raw="raw_L{}.npz", rule="line >= 2, c >= 10 (skip the first two lines)"),
         "full": dict(harvest={l: H / "gemma_cw_harvest_full" for l in (10, 15)}, raw="raw_full_L{}.npz", rule="every position, no warm-up skip")}
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")
def q16(P): s = float(np.abs(P).max() / 32000) or 1.0; return b64(np.round(P / s).astype(np.int16)), s
def pca(A):
    Ac = A - A.mean(0); _, s, Vt = np.linalg.svd(Ac, full_matrices=False); return Ac, Vt, s ** 2 / len(A)
out = dict(K=K, layers=LAYERS, conds=list(CONDS), rule={c: v["rule"] for c, v in CONDS.items()}, n_raw={}, n_centroids={}, sets={}, L={})
def load_cells(W, cname):
    """merge the two shards of one harvest: (cell index arrays, counts, keep mask, cell metadata)"""
    c0, c1 = np.load(W / "s0/cells.npz"), np.load(W / "s1/cells.npz")
    common, i0, i1 = np.intersect1d(c0["cells"], c1["cells"], return_indices=True); ki = list(json.load(open(W / "s0/meta.json"))["conds"]).index(cname)
    n0, n1 = c0["n"][ki, 0][i0].astype(float), c1["n"][ki, 0][i1].astype(float); keep = (n0 >= 32) & (n1 >= 32)
    avg = lambda field: (c0[field][ki, 0][i0] * n0 + c1[field][ki, 0][i1] * n1)[keep] / (n0 + n1)[keep]
    meta = dict(w=c0["w"][i0][keep].astype(int).tolist(), c=c0["c"][i0][keep].astype(int).tolist(), n=(n0 + n1)[keep].astype(int).tolist(),
                line=np.round(avg("mean_line"), 2).tolist(), G=np.round(avg("mean_dlu"), 2).tolist(), pend=np.round(avg("frac_pend"), 3).tolist())
    return i0, i1, n0, n1, keep, meta
out["layers_by_cond"] = {}
for cname, cv in CONDS.items():
    layers = [l for l in LAYERS if l in cv["harvest"] and all((cv["harvest"][l] / f"s{sh}" / f"{cname}_all_L{l}.npy").exists() for sh in (0, 1)) and (H / cv["raw"].format(l)).exists()]
    if not layers: print(f"[{cname}] nothing harvested, skipped"); continue
    out["layers_by_cond"][cname] = layers
    # cells are the same for every layer of one harvest but differ between harvests (different document sets); use the
    # harvest of the first layer for the stored metadata and assert the others match on (w, c)
    W0 = cv["harvest"][layers[0]]; i0, i1, n0, n1, keep, cen_meta = load_cells(W0, cname)
    out["sets"][cname] = {"cen": dict(meta=cen_meta)}; out["n_centroids"][cname] = int(keep.sum()); REF = None; cache = {W0: (i0, i1, n0, n1, keep)}
    for layer in layers:
        W = cv["harvest"][layer]
        if W not in cache:
            i0_, i1_, n0_, n1_, keep_, meta_ = load_cells(W, cname); assert meta_["w"] == cen_meta["w"] and meta_["c"] == cen_meta["c"], f"{cname} L{layer}: cell set differs between harvests"; cache[W] = (i0_, i1_, n0_, n1_, keep_)
        i0, i1, n0, n1, keep = cache[W]
        z = np.load(H / cv["raw"].format(layer)); X = z["acts"].astype(np.float64)
        raw_meta = {k: z[k].astype(int).tolist() for k in ["w", "c", "line", "L", "U", "pend", "tok_len", "doc", "pos"]}
        raw_meta["G"] = (z["U"].astype(int) - z["L"].astype(int)).tolist()
        if REF is None: out["sets"][cname]["raw"] = dict(meta=raw_meta); out["n_raw"][cname] = int(len(X)); REF = raw_meta
        else: assert raw_meta["doc"] == REF["doc"] and raw_meta["pos"] == REF["pos"], f"{cname} layer {layer} sampled different positions"
        C = (np.load(W / f"s0/{cname}_all_L{layer}.npy")[i0][keep].astype(np.float64) + np.load(W / f"s1/{cname}_all_L{layer}.npy")[i1][keep].astype(np.float64)) / (n0 + n1)[keep, None]
        Xr, Vr, var_r = pca(X); Cc, Vc, var_c = pca(C); tot_r, tot_c = float(var_r.sum()), float(var_c.sum())
        d = dict(tot_var_raw=round(tot_r, 1), tot_var_centroids=round(tot_c, 2),
                 frames={"raw": dict(evr=[round(float(v / tot_r), 5) for v in var_r[:K]]), "cen": dict(evr=[round(float(v / tot_c), 5) for v in var_c[:K]])}, proj={})
        for sname, Ac, tot in [("raw", Xr, tot_r), ("cen", Cc, tot_c)]:
            for fname, V in [("raw", Vr), ("cen", Vc)]:
                P = Ac @ V[:K].T; enc, sc = q16(P)
                sh = [round(float((P[:, j] ** 2).mean() / tot), 5) for j in range(K)]      # share of this set's variance along frame PC j
                d["proj"][f"{sname}|{fname}"] = dict(p=enc, scale=sc, share=sh, cum=[round(float(sum(sh[:j + 1])), 5) for j in range(K)])
        d["principal_cosines"] = [round(float(v), 4) for v in np.linalg.svd(Vr[:K] @ Vc[:K].T, compute_uv=False)]   # overlap of the two top-K subspaces
        d["capture"] = {str(k): dict(cen_in_raw=round(float(((Cc @ Vr[:k].T) ** 2).sum() / len(Cc) / tot_c), 4),      # one set's variance inside the other's top-k
                                     raw_in_cen=round(float(((Xr @ Vc[:k].T) ** 2).sum() / len(Xr) / tot_r), 4)) for k in (3, 10, 50, 200)}
        out["L"][f"{cname}|{layer}"] = d
        print(f"[{cname}] L{layer}: raw N {len(X)} centroids {len(C)}"); print("  raw evr", d["frames"]["raw"]["evr"][:5]); print("  cen evr", d["frames"]["cen"]["evr"][:5])
        print("  principal cosines:", d["principal_cosines"][:5]); print("  capture:", d["capture"])
        del X, Xr, Vr, Cc, Vc, z
(H / "raw_vs_centroid_data.json").write_text(json.dumps(out, separators=(",", ":")))
print("wrote", H / "raw_vs_centroid_data.json", round((H / "raw_vs_centroid_data.json").stat().st_size / 1e6, 1), "MB")
