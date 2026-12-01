# The data behind the interactive figures of "A theoretical account of the count x width sheet":
# reads the large arrays (harvests and theory caches, not committed) and writes the JSON payloads that
# the figure scripts inline into the HTML figures.
#
#   data_toy_chart.json           the toy (d = 8, 2-8 task) at layer 1: (c, L, U) centroids, (c, w) centroids
#                                 and a raw-activation sample, each with its theory position (c, L, U; a
#                                 (c, w) state at L = U = w) and the model position (the layer's top-6 PCs
#                                 mapped by a count-weighted similarity Procrustes fit), with the fits' R²
#                                 (the numbers of figure 22, whose step figure inlines them)
#   data_gemma_frames.json        Gemma-2-9B layer 10 (c, w) centroids and a raw sample in two PCA frames
#                                 (figure 23)
#   data_forecast.json            the coordinate embedding and the next-newline and all-newline forecast
#                                 embeddings of the 2-8 task's 11,004 (c, w) states at a ladder of horizons D
#                                 (figure 24)
#   data_theory_layers.json       the toy (layers 1 and 2) and Gemma-2-9B (layers 10 and 15) against the
#                                 coordinate embedding and the all-newline forecast embedding at D = 32 (figure 25)
#   data_theory_layers_steps.json step 2's orientation and the toy's centroids fitted onto Gemma's at both
#                                 layers (figure 25's step 5 and Free explore)
#
# Every fit is a count-weighted similarity Procrustes map (rotation, reflection allowed, one uniform scale and
# a shift) from a layer's top six centroid principal components onto a three-number target, and R² is the
# share of the target's count-weighted variance it reproduces.
#
# Inputs (data/, not committed; see the README, "Data"):
#   cache_rawcent_4847f627.npz            from harvest_toy_centroids.py
#   cache_hazard_wc.npz                   the theory chart of the (c, w) states (committed)
#   cache_mss_forecast_gt_skip3.npz       from make_theory_forecasts.py --skip-lines 3
#   linewrap_blog_explorer_big_skip3.html from make_forecast_embeddings.py big --skip-lines 3
#   cache_gemma_l10_frames.npz            from extract_gemma_frames.py
#   gemma2_9b_cw_L10.npz, gemma2_9b_cw_L15.npz    Gemma-2-9B (c, w) centroid PCs (see the README)
# Outputs: data/data_*.json as above.
#
# Usage (from the repo root): uv run --project linewrap_theory linewrap_theory/make_figure_data.py
# CPU only. Takes about two minutes and 4 GB of RAM.
import base64
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSER = os.path.join(HERE, "data")      # inputs: the large arrays

# The published figures use the d = 8 toy trained on the 2-8 task (run 4847f627).
VARIANTS = {"": dict(run="4847f627", d=8, task="2–8 task", gt=None, explorer="linewrap_blog_explorer_big.html")}
VARIANT = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else ""
V = VARIANTS[VARIANT]
CACHE = V.get("cache", V["run"])            # cache_rawcent_<CACHE>.npz
L1, L2 = V.get("l1", "layer 1"), V.get("l2", "layer 2")
FITK = V.get("fit_pcs", 6)                 # PCs per side in the model-to-target fits (6 = the published widgets)
OUTDIR = os.path.join(HERE, "data")       # outputs: the JSON payloads
# ground truth skips the first GT_SKIP lines of every document, as the toys' centroids do (Kyle 2026-10-26: "uniform
# across the board"; the theory caches skipped 2 lines and the explorer editions 1). GT_SKIP=2 in the environment
# reads the original caches, a check that only the skip moves the numbers.
GT_SKIP = int(os.environ.get("GT_SKIP", 3))
_sfx = lambda dflt: "" if GT_SKIP == dflt else f"_skip{GT_SKIP}"      # (each builder's own default carries no suffix)
FORECAST_GT = os.path.join(BROWSER, f"cache_mss_forecast_gt{_sfx(2)}.npz")


def _gt():
    """the variant's own theory on its (c, w) cells (None for the default 2-8 build)"""
    if not V["gt"]:
        return None
    G = np.load(os.path.join(BROWSER, f"cache_mss_gt_{V['gt']}{_sfx(2)}.npz"))
    return {k: G[k] for k in ("c", "w", "mass", "HZ", "chart")}


def _wpca6(X, w):
    """mass-weighted PCA scores (top 6), as make_manifold_compare.py ships its ground-truth slots"""
    mu = (w[:, None] * X).sum(0) / w.sum(); Xc = X - mu
    vals, vecs = np.linalg.eigh((w[:, None] * Xc).T @ Xc / w.sum())
    return Xc @ vecs[:, ::-1][:, :6]


def _prefix_ns():
    """exec the toy-chart pipeline's prefix (toy_chart_fits.py); for a variant, point its (c, w)
    chart lookup (WC / WCPOS, used by wc_rows) at the variant's own theory cells"""
    src = open(os.path.join(HERE, "toy_chart_fits.py")).read()
    ns = {"__file__": os.path.join(HERE, "toy_chart_fits.py"), "__name__": "final"}
    cwd = os.getcwd(); os.chdir(HERE)
    try:
        exec(compile(src[:src.index('payload = {"runs": []}')], "toy_chart_fits_prefix", "exec"), ns)
    finally:
        os.chdir(cwd)
    G = _gt()
    if G is not None:
        ns["WC"] = {"w": G["w"], "c": G["c"], "chart": G["chart"]}
        ns["WCPOS"] = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(G["w"], G["c"]))}
        print(f"  ({VARIANT}: {len(G['c']):,} theory cells from cache_mss_gt_{V['gt']}.npz)")
    return ns


def q16(X):
    """(n, 3) float -> {lo, scale, b}: uint16 per coordinate, interleaved xyz."""
    X = np.asarray(X, np.float64)
    lo = X.min(0); hi = X.max(0); sc = np.where(hi > lo, (hi - lo) / 65535.0, 1.0)
    q = np.clip(np.round((X - lo) / sc), 0, 65535).astype("<u2")
    return {"lo": [float(v) for v in lo], "scale": [float(v) for v in sc],
            "b": base64.b64encode(q.tobytes()).decode()}


def u8(a):
    return base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()


def u16(a):
    return base64.b64encode(np.asarray(a, "<u2").tobytes()).decode()


def wprocrustes(X, Y, w, scale=True):
    """count-weighted Procrustes of X onto Y (rotation + reflection [+ uniform scale] + shift);
    returns (mapped X, r2 = share of Y's weighted variance reproduced)."""
    X = np.asarray(X, float); Y = np.asarray(Y, float); w = np.asarray(w, float)
    W = w.sum(); mx = (w[:, None] * X).sum(0) / W; my = (w[:, None] * Y).sum(0) / W
    Xc, Yc = X - mx, Y - my
    U, sig, Vt = np.linalg.svd((w[:, None] * Yc).T @ Xc, full_matrices=False)
    R = U @ Vt
    Z = Xc @ R.T
    s = float(sig.sum() / (w[:, None] * Z ** 2).sum()) if scale else 1.0
    out = s * Z + my
    resid = float((w[:, None] * (out - Y) ** 2).sum()); syy = float((w[:, None] * Yc ** 2).sum())
    return out, 1 - resid / syy, (R, s, mx, my)


def write(name, obj):
    os.makedirs(OUTDIR, exist_ok=True); path = os.path.join(OUTDIR, f"data_{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    print(f"wrote {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.2f} MB)")


# ---------------------------------------------------------------- toy chart (W1)
def _lines_seen(z, g, bases):
    """mean of min(lines seen, 9) per cell over its skip-warmup rows (band 3, both seed halves): the
    harvest's label sums carry min(line_idx, 9) in column 2 (harvest_toy_centroids.py), so no re-harvest."""
    num, den = {}, {}
    for h in (0, 1):
        k = z[f"h{h}_{g}_key"]; sel = (k % 4) == 3
        for b, c, l in zip(k[sel] // 4, z[f"h{h}_{g}_cnt"][sel], z[f"h{h}_{g}_lab"][sel, 2]):
            num[b] = num.get(b, 0.0) + float(l); den[b] = den.get(b, 0) + int(c)
    return np.array([num[b] / den[b] for b in bases])


def export_toy_chart(run=None):
    run = run or V["run"]
    ns = _prefix_ns(); z = np.load(os.path.join(BROWSER, f"cache_rawcent_{CACHE if run == V['run'] else run}.npz"))
    dm = int(z["d_model"][0])
    tabs = {g: ns["align"](z, g, dm) for g in ns["GROUPS"]}
    t = tabs["cLU"]; cnt = (t["cnt0"] + t["cnt1"]).astype(float); Xp = (t["A0"] + t["A1"]) / cnt[:, None]
    mu = (cnt[:, None] * Xp).sum(0) / cnt.sum(); C = (cnt[:, None] * (Xp - mu)).T @ (Xp - mu) / cnt.sum()
    _, vecs = np.linalg.eigh(C); ns["NFIT"] = FITK; V6 = vecs[:, ::-1][:, :ns["NFIT"]]
    WC = ns["WC"]; WARM_C = ns["WARM_C"]
    out = {"run": run, "label": f"Toy d = {V['d']} · {L1}", "groups": {}}
    maps = {}
    for g in ns["GROUPS"]:
        t = tabs[g]; cc_row = t["base"] // 1_000_000 if g == "cLU" else t["base"] // 256
        m = (t["band"] == 3) & (cc_row > WARM_C)
        ub, w, X6, noise, med = ns["pool_view"](t, m, mu, V6)
        if g == "cLU":
            c = ub // 1_000_000; L = (ub // 1000) % 1000; U = ub % 1000
            Y = np.column_stack([c, L, U]).astype(float); wid = (L + U) / 2.0
            lab = {"c": u8(c), "L": u8(L), "U": u8(U)}
        else:
            tr = ns["wc_rows"](ub); ok = tr >= 0
            ub, w, X6, tr = ub[ok], w[ok], X6[ok], tr[ok]
            c = ub // 256; wv = ub % 256
            Y = np.column_stack([c, wv, wv]).astype(float); wid = wv.astype(float)   # (c, w) at L = U = w (Kyle 2026-10-26)
            lab = {"c": u8(c), "w": u8(wv)}
        rig = ns["procrustes"](X6, Y, w); lin = ns["linfit"](X6, Y, w)
        R = np.array(rig["R"]).reshape(3, -1); A = rig["s"] * X6 @ R.T + np.array(rig["t"])
        maps[g] = (R, rig["s"], np.array(rig["t"]))
        if g == "cLU":   # mean min(lines seen, 9), in 1/20ths; not for (c, w) cells, where it is width again (R² 0.985)
            lab["lines"] = u8(np.round(_lines_seen(z, g, ub) * 20))
        out["groups"][g] = {"N": int(len(ub)), "theory": q16(Y), "model": q16(A), "lab": lab,
                            "width": u8(np.round(wid)), "count": u16(np.minimum(w, 65535)),
                            "r2": {"rigid": rig["r2"], "linear": lin["r2"]}}
        print(f"  toy {g}: {len(ub):,} cells · rigid R² {rig['r2']} · linear R² {lin['r2']}")
    # raw activations (skip-warmup positions), mapped by the (c, L, U) cells' rigid fit
    Xr6 = (z["raw_a1"].astype(np.float64) - mu) @ V6
    rc = z["raw_c"].astype(int); rL = z["raw_L"].astype(int); rU = z["raw_U"].astype(int); rn = z["raw_n"].astype(int)
    keep = (rn >= 3) & (rc > WARM_C)
    idx = np.flatnonzero(keep); idx = idx[:: max(1, len(idx) // ns["RAW_CAP"])][: ns["RAW_CAP"]]
    R, s, tt = maps["cLU"]
    out["raw"] = {"N": int(len(idx)), "theory": q16(np.column_stack([rc, rL, rU])[idx]),
                  "model": q16(s * Xr6[idx] @ R.T + tt),
                  "lab": {"c": u8(rc[idx]), "L": u8(rL[idx]), "U": u8(rU[idx]), "n": u8(np.minimum(rn[idx], 255))},
                  "width": u8(np.round((rL[idx] + rU[idx]) / 2.0))}
    print(f"  toy raw: {len(idx):,} of {int(keep.sum()):,} skip-warmup positions")
    # the same activations in their own top-3 PCs, for the right pane's align toggle (Kyle 2026-10-19). No chart fit:
    # only turned (det +1; a PC's sign is free, so PC 3 flips if the best turn is a mirror) and scaled to face and
    # fill like the fitted cloud, so the toggle shows what the fit changes rather than a 159-degree spin
    Xk = z["raw_a1"][keep].astype(np.float64); rmu = Xk.mean(0)
    ev, vr = np.linalg.eigh((Xk - rmu).T @ (Xk - rmu) / len(Xk)); ev, vr = ev[::-1], vr[:, ::-1]
    P3 = (z["raw_a1"][idx].astype(np.float64) - rmu) @ vr[:, :3]; Afit = s * Xr6[idx] @ R.T + tt; one = np.ones(len(idx))
    _, _, (Q, _, mp, ma) = wprocrustes(P3, Afit, one, scale=False)
    if np.linalg.det(Q) < 0:
        P3[:, 2] *= -1; _, _, (Q, _, mp, ma) = wprocrustes(P3, Afit, one, scale=False)
    Z = (P3 - mp) @ Q.T; Z *= np.sqrt(((Afit - ma) ** 2).sum(1).mean() / (Z ** 2).sum(1).mean())
    share3 = float(ev[:3].sum() / ev.sum()); r2 = 1 - ((Z + ma - Afit) ** 2).sum() / ((Afit - ma) ** 2).sum()
    out["raw"]["pcs"] = q16(Z + ma); out["raw"]["share3"] = share3
    print(f"  toy raw own PCs: top-3 hold {share3:.4f} of the variance; turned onto the fit, R² {r2:.3f}")
    write("toy_chart", out)


# ---------------------------------------------------------------- Gemma L10 frames (W2)
def export_gemma_frames():
    G = np.load(os.path.join(BROWSER, "cache_gemma_l10_frames.npz"))
    cw = G["cen_n"].astype(float)
    A_cen = G["X_cen_raw"].astype(float); B_cen = G["X_cen_cen"].astype(float)
    A_raw = G["X_raw_raw"].astype(float); B_raw = G["X_raw_cen"].astype(float)
    # rotate the raw frame onto the centroid frame using the centroids (no scale)
    _, _, (R, s, mx, my) = wprocrustes(A_cen, B_cen, cw, scale=False)
    rot = lambda X: (X - mx) @ R.T
    A_cen = rot(A_cen); A_raw = rot(A_raw)
    # frame scales: raw frame framed on the raw cloud, centroid frame on the centroids
    def rms(X, w=None):
        w = np.ones(len(X)) if w is None else w
        m = (w[:, None] * X).sum(0) / w.sum(); return float(np.sqrt((w * ((X - m) ** 2).sum(1)).sum() / w.sum())), m
    sa, ma = rms(A_raw); sb, mb = rms(B_cen, cw)
    A_cen = (A_cen - ma) / sa; A_raw = (A_raw - ma) / sa
    B_cen = (B_cen - mb) / sb; B_raw = (B_raw - mb) / sb
    out = {"label": "Gemma-2-9B · layer 10",
           "cen": {"N": int(len(cw)), "A": q16(A_cen), "B": q16(B_cen),
                   "c": u8(G["cen_c"]), "w": u8(G["cen_w"]), "count": u16(np.minimum(cw, 65535))},
           "raw": {"N": int(len(G["raw_c"])), "A": q16(A_raw), "B": q16(B_raw),
                   "c": u8(G["raw_c"]), "w": u8(G["raw_w"])},
           "share": {"raw_in_raw": float(G["cum3_raw_raw"]), "cen_in_cen": float(G["cum3_cen_cen"]),
                     "cen_in_raw": float(G["cum3_cen_raw"]), "raw_in_cen": float(G["cum3_raw_cen"])}}
    print(f"  gemma: {out['cen']['N']:,} centroids, {out['raw']['N']:,} raw; shares {out['share']}")
    write("gemma_frames", out)


# ---------------------------------------------------------------- forecast explorer (W3)
STOPS = None   # every horizon in the explorer payload (Kyle 2026-10-17: the 12-stop ladder jumped)


def export_forecast():
    h = open(os.path.join(BROWSER, V["explorer"].replace(".html", f"{_sfx(1)}.html"))).read()
    P = json.loads(re.search(r'<script id="blog-payload" type="application/json">(.*?)</script>', h, re.S).group(1))
    cw = P["cw"]; N = len(cw["c"])
    c = np.array(cw["c"], float); w = np.array(cw["w"], float); wt = np.array(cw["weight"], float)
    # register plane: centered, unit weighted RMS radius, z = 0
    reg = np.column_stack([c, w, np.zeros(N)])
    m = (wt[:, None] * reg).sum(0) / wt.sum(); reg = reg - m
    reg /= np.sqrt((wt * (reg ** 2).sum(1)).sum() / wt.sum())

    def dec(p):
        u = np.frombuffer(base64.b64decode(p["b"]), "<u2").reshape(N, 3).astype(float)
        return np.array(p["lo"]) + u * np.array(p["scale"])
    out = {"N": N, "c": u8(c), "w": u8(w), "register": q16(reg), "stats": {}}
    # one consistent orientation across the whole ladder (Kyle 2026-10-06: per-D alignment onto the flat
    # register plane leaves the out-of-plane axis free, so neighbouring D could flip). Chain instead:
    # next-newline D = 8 (the opening view) is rotated onto the register plane; every other next-newline D
    # onto its already-aligned neighbour; marginal D = 8 onto next-newline D = 8 (the two agree while the
    # horizon stays on the current line), then outward along the marginal ladder the same way.
    def unit(met, k):
        E = dec(cw["emb"][met][P["ks"][met].index(k)])
        E = E - (wt[:, None] * E).sum(0) / wt.sum()
        return E / np.sqrt((wt * (E ** 2).sum(1)).sum() / wt.sum())
    def chain(met, ladder, anchor_k, anchor_to):
        al = {anchor_k: wprocrustes(unit(met, anchor_k), anchor_to, wt, scale=False)[0]}
        i0 = ladder.index(anchor_k)
        for path in (ladder[i0 + 1:], ladder[:i0][::-1]):
            prev = al[anchor_k]
            for k in path:
                al[k] = wprocrustes(unit(met, k), prev, wt, scale=False)[0]; prev = al[k]
        return al
    ladders = {met: list(P["ks"][met]) for met in ("next_nl", "marg_nl")}
    aligned = {"next_nl": chain("next_nl", ladders["next_nl"], 8, reg)}
    aligned["marg_nl"] = chain("marg_nl", ladders["marg_nl"], 8, aligned["next_nl"][8])
    # display: every embedding centred on its visual centre (middle of its 0.5-99.5% range) and scaled to the
    # same visual radius (99th percentile distance from that centre). Unit RMS let the on-screen size swing by
    # about ±25% and the shape drift off-centre across D; size across D carries no meaning (each is its own PCA)
    def visual(X):
        lo, hi = np.quantile(X, 0.005, axis=0), np.quantile(X, 0.995, axis=0); X = X - (lo + hi) / 2
        return X / np.quantile(np.linalg.norm(X, axis=1), 0.99)
    for met, ladder in ladders.items():
        disp = {k: visual(aligned[met][k]) for k in ladder}
        out["stats"][met] = {"D": ladder, "emb": [q16(disp[k]) for k in ladder]}
        aligned[met] = disp
        steps = [float(np.sqrt((wt * ((aligned[met][b] - aligned[met][a]) ** 2).sum(1)).sum() / wt.sum()))
                 for a, b in zip(ladder, ladder[1:])]
        print(f"  forecast {met}: {len(ladder)} horizons {ladder[0]}..{ladder[-1]}; rms step between neighbours {np.round(steps, 2).tolist()}")
    write("forecast", out)


# ---------------------------------------------------------------- theory vs model across layers (W4b)
def _toy_cw_layer(lnum, run=None):
    """(c, w) centroids of the toy at L<lnum>post: the toy-chart pipeline (skip-warmup view), 8-D means."""
    ns = _prefix_ns(); ns["LNUM"] = lnum; z = np.load(os.path.join(BROWSER, f"cache_rawcent_{run or CACHE}.npz"))
    dm = int(z["d_model"][0]); t = ns["align"](z, "cW", dm)
    m = (t["band"] == 3) & ((t["base"] // 256) > ns["WARM_C"])
    ub, w, X, _, _ = ns["pool_view"](t, m, np.zeros(dm), np.eye(dm))
    ok = ns["wc_rows"](ub) >= 0
    return ub[ok] // 256, ub[ok] % 256, w[ok].astype(float), X[ok]


def _top_pcs(X, w, k):
    mu = (w[:, None] * X).sum(0) / w.sum(); Xc = X - mu
    _, V = np.linalg.eigh((w[:, None] * Xc).T @ Xc / w.sum())
    return Xc @ V[:, ::-1][:, :k]


def export_theory_layers():
    """Kyle 2026-10-06: early layers against the register plane, middle layers against the forecast
    embedding. 2026-10-23: every fit maps the layer's top-6 count-weighted (c, w) centroid PCs (Gemma: from
    gemma_cw/ since 2026-10-26) onto a 3-number target by one similarity Procrustes
    (rotation/reflection, uniform scale, shift), count-weighted; R² = share of the target's variance
    reproduced. Targets: the register plane (c, w, 0) in characters (flat; the model's third aligned axis is
    its bend out of the plane) or the theory's top-3 PCs at D = 32 -- exactly what is drawn, so the picture
    is the fit."""
    FG = np.load(FORECAST_GT)

    def theory(proc):           # the task's forecast embedding at D = 32: its top-6 mass-weighted PCs on its (c, w) cells
        return (FG[f"{proc}_c"].astype(int), FG[f"{proc}_w"].astype(int),
                _wpca6(FG[f"{proc}_HZ"][:, :32].astype(np.float64), FG[f"{proc}_mass"]))
    # Gemma-2-9B: the (c, w) centroids' top-6 count-weighted PCs at layers 10 and 15 (gemma_cw/, harvested 2026-10-26 on the
    # cells of the old caches; README there), with document halves for a held-out score
    GW = {L: np.load(os.path.join(BROWSER, f"gemma2_9b_cw_L{L}.npz")) for L in (10, 15)}
    gem = lambda z: (z["c"].astype(int), z["w"].astype(int), z["n"].astype(float), z["X"][:, :6].astype(np.float64))
    layers = {
        "toy": {"gt": "u28", "theory": V["task"],
                "early": (_toy_cw_layer(1), f"Toy d = {V['d']} · {L1}"), "mid": (_toy_cw_layer(2), f"Toy d = {V['d']} · {L2}")},
        "gemma": {"gt": "emp", "theory": "1–15 empirical task",
                  "early": (gem(GW[10]), "Gemma-2-9B · layer 10"), "mid": (gem(GW[15]), "Gemma-2-9B · layer 15")}}
    out = {}
    for pair, spec in layers.items():
        if pair == "toy" and V["gt"]:
            G = _gt(); gc, gw = G["c"].astype(int), G["w"].astype(int); GX = _wpca6(G["HZ"][:, :32].astype(np.float64), G["mass"])
        else:
            gc, gw, GX = theory(spec["gt"])
        gpos = {(a, b): i for i, (a, b) in enumerate(zip(gc, gw))}
        out[pair] = {}
        for stage in ("early", "mid"):
            (mc, mw, mn, MX), label = spec[stage]
            keep = [(i, gpos[(a, b)]) for i, (a, b) in enumerate(zip(mc, mw)) if (a, b) in gpos and 20 <= b <= 150 and 10 <= a <= 150]
            mi = np.array([k[0] for k in keep]); ti = np.array([k[1] for k in keep]); wt = mn[mi]
            X6 = _top_pcs(MX[mi], wt, min(6, MX.shape[1]))                  # the fitted side: top-6 PCs
            reg = np.column_stack([mc[mi], mw[mi], np.zeros(len(mi))]).astype(float); fc3 = GX[ti][:, :3]   # 3-number targets
            A_reg, r2_reg, _ = wprocrustes(X6, reg, wt, scale=True)
            A_fc, r2_fc, _ = wprocrustes(X6, fc3, wt, scale=True)
            if pair == "gemma":           # held out: fit on one document half's centroids, score on the other's (log only)
                z = GW[10 if stage == "early" else 15]
                h = [(z[f"X_h{k}"][:, :6].astype(np.float64)[mi], z[f"n_h{k}"].astype(float)[mi]) for k in (0, 1)]
                def held(Y):
                    _, _, (R, s_, mx, my) = wprocrustes(h[0][0], Y, h[0][1], scale=True); P = s_ * (h[1][0] - mx) @ R.T + my; w1 = h[1][1]
                    return 1 - (w1[:, None] * (P - Y) ** 2).sum() / (w1[:, None] * (Y - (w1[:, None] * Y).sum(0) / w1.sum()) ** 2).sum()
                print(f"  gemma {stage}: held out (fit half 0 -> score half 1) register {held(reg):.3f} · forecast {held(fc3):.3f}")
            if stage == "early":
                T3, M3 = reg, A_reg
                tl, ts, ms = f"Theory · {'toy' if pair == 'toy' else 'Gemma-2-9B'}", "coordinate embedding: each (<i>c</i>, <i>w</i>) state at its coordinates", "(<i>c</i>, <i>w</i>) centroids, aligned to the coordinate embedding"
            else:
                T3, M3 = fc3, A_fc
                tl, ts, ms = f"Theory · {'toy' if pair == 'toy' else 'Gemma-2-9B'}", "all-newline forecast embedding, <i>D</i> = 32, top-3 PCs", "(<i>c</i>, <i>w</i>) centroids, aligned to the forecast embedding"
            out[pair][stage] = {"N": int(len(mi)), "theory": q16(T3), "model": q16(M3), "c": u8(mc[mi]), "w": u8(mw[mi]),
                                "count": u16(np.minimum(wt, 65535)), "r2": {"reg": round(r2_reg, 4), "fc": round(r2_fc, 4)},
                                "label": label, "theoryLabel": tl, "theorySub": ts, "modelSub": ms}
            print(f"  {pair} {stage}: {len(mi):,} cells · R² register {r2_reg:.3f} · forecast {r2_fc:.3f} · {label}")
    write("theory_layers", out)


# ---------------------------------------------------------------- figure 25's steps
def _dec(p, n):
    """a payload's {lo, scale, b} back to an (n, 3) array, as PG.q16 does"""
    u = np.frombuffer(base64.b64decode(p["b"]), "<u2").reshape(n, 3).astype(float)
    return np.array(p["lo"]) + u * np.array(p["scale"])


def _u8(s):
    return np.frombuffer(base64.b64decode(s), np.uint8).astype(int)


def _norm(g):
    """the page's normalization: centre on the theory's mean, scale its RMS radius to 0.36 (both theory and model)"""
    n = g["N"]; T = _dec(g["theory"], n); M = _dec(g["model"], n); m = T.mean(0)
    s = 0.36 / np.sqrt(((T - m) ** 2).sum(1).mean())
    return (T - m) * s, (M - m) * s


def toy_mid_orientation(lay):
    """the rotation (reflection allowed, no scaling) that best lays the toy's layer-2 forecast embedding onto Gemma's
    layer-15 one, on the cells both have; applied to the whole toy layer-2 scene, it changes no fit"""
    t, g = lay["toy"]["mid"], lay["gemma"]["mid"]
    Tt, _ = _norm(t); Tg, _ = _norm(g)
    tpos = {(a, b): i for i, (a, b) in enumerate(zip(_u8(t["c"]), _u8(t["w"])))}
    pairs = [(tpos[(a, b)], j) for j, (a, b) in enumerate(zip(_u8(g["c"]), _u8(g["w"]))) if (a, b) in tpos]
    A = Tt[[p[0] for p in pairs]]; B = Tg[[p[1] for p in pairs]]
    A = A - A.mean(0); B = B - B.mean(0)
    U, _, Vt = np.linalg.svd(B.T @ A)
    R = U @ Vt                                        # A @ R.T ~ B
    print(f"  step 2 orientation: toy onto Gemma on {len(pairs):,} shared cells, det {np.linalg.det(R):+.0f}")
    return [float(x) for x in R.ravel()]


def toy_onto_gemma(lay):
    """per layer pair (toy 1 / Gemma 10 for Free explore, toy 2 / Gemma 15 for step 5 and Free explore): the toy's (c, w)
    centroids, their top-6 count-weighted PCs on the cells Gemma also has, fitted by one count-weighted similarity
    Procrustes map onto Gemma's positions as the figure shows them (Gemma's centroids aligned to its theory); returns
    Gemma's indices of those cells (the same at both layers), and per layer the fitted toy positions (in the payload's
    units) and the fit's R²"""
    out = {}
    for stage, tl in (("early", 1), ("mid", 2)):
        g = lay["gemma"][stage]; n = g["N"]; GM = _dec(g["model"], n); gc, gw = _u8(g["c"]), _u8(g["w"])
        tc, tw, tn, TX = _toy_cw_layer(tl)
        tpos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(tc, tw))}
        keep = [(j, tpos[(int(a), int(b))]) for j, (a, b) in enumerate(zip(gc, gw)) if (int(a), int(b)) in tpos]
        gi = np.array([k[0] for k in keep]); ti = np.array([k[1] for k in keep]); wt = tn[ti]
        S6 = _top_pcs(TX[ti], wt, min(6, TX.shape[1]))
        A, r2, _ = wprocrustes(S6, GM[gi], wt, scale=True)
        print(f"  toy layer {tl} onto Gemma's displayed layer-{10 if stage == 'early' else 15} positions: {len(gi):,} cells, R² {r2:.3f}")
        if "gi" in out:
            assert out["gi"] == u16(gi), "the shared cells differ between layers"
        out["gi"] = u16(gi)
        out[stage] = {"A": q16(A), "r2": round(float(r2), 4)}
    return out


def export_theory_layers_steps():
    """step 2's orientation and the toy's centroids fitted onto Gemma's (step 5, Free explore), beside
    data_theory_layers.json"""
    lay = json.load(open(os.path.join(OUTDIR, "data_theory_layers.json")))
    write("theory_layers_steps", {"orient": {"toyMid": toy_mid_orientation(lay)}, "gtoy": toy_onto_gemma(lay)})


if __name__ == "__main__":
    export_toy_chart()
    export_gemma_frames()
    export_forecast()
    export_theory_layers()
    export_theory_layers_steps()
