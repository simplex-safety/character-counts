# Shared loaders for the blog manifold widgets — the (c, w) centroid clouds of
# the trained models in their own count-weighted top-6 PC frames, plus the
# sampled raw activations, all keyed by (c, true width w).
#
# The pooling recipes are copied VERBATIM from the layer-2 version of toy_chart_fits.py (not in this repository)
# (which stays the original L2post builder, untouched) so the two widgets show
# the same cells; [recipe: make_rawcent_align_blog_L2] marks the copies.
#
# Every loader returns a dict:
#     label, family ('u28' = token lengths 2-8, widths 20-150, uniform p;
#                    'emp' = lengths 1-15 empirical p, widths 20-150),
#     c, w      int arrays (cells), cnt  weights (counts or occupancy mass),
#     X6        (N, 6) cells in the source's own count-weighted PCs,
#     cdims     how many of those columns are real (6; 3 for Gemma L10, whose
#               export carries the centroid-PCA top-3 only — columns 3..5 zero),
#     ev3       top-3 share of the cells' variance in that frame,
#     noise     split-half noise share or None,
#     pm        P(newline next) per cell or None,
#     raw       None or dict(c, w, L, U, n, p, X6 (M, 6), dims) — dims = 6, or
#               3 when only the top-3 are known (Gemma's exports), in which case
#               columns 3..5 are zero and the raw cloud is only meaningful in
#               the source's own frame (or, for L10, in any frame of its 3-D cells).
#
# Layer: load_toy / load_wctoy take lnum (2 = L2post, the default; 1 = L1post,
# whose labels get a " · L1post" suffix). Gemma: load_gemma() = L15 (the L2
# partner), load_gemma_l10() = L10 (the L1 partner).
import base64
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MINC_ROW = 32
MINC_BIN = 96
NALIGN = 6          # PCs kept per source (alignment happens in the browser)
WARM_C = 10
RAW_CAP = 15000


def b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(a.astype(dt)).tobytes()).decode()


def q16(a):
    a = np.asarray(a, np.float64)
    lo, hi = float(a.min()), float(a.max())
    sc = max(hi - lo, 1e-12) / 65535.0
    return {"lo": lo, "scale": sc, "b": b64(np.round((a - lo) / sc), np.uint16)}


def q8(a):
    a = np.asarray(a, np.float64)
    lo, hi = float(a.min()), float(a.max())
    sc = max(hi - lo, 1e-12) / 255.0
    return {"lo": lo, "scale": sc, "b": b64(np.round((a - lo) / sc), np.uint8)}


def pca(X, w):
    W = w.sum()
    mu = (w[:, None] * X).sum(0) / W
    Xc = X - mu
    C = (w[:, None] * Xc).T @ Xc / W
    vals, vecs = np.linalg.eigh(C)
    return mu, vecs[:, ::-1], vals[::-1]


def align_to(X, Y, w):
    """count-weighted Procrustes (rotation+scale+reflection) mapping X onto Y."""
    W = w.sum()
    mx = (w[:, None] * X).sum(0) / W; my = (w[:, None] * Y).sum(0) / W
    Xc = X - mx; Yc = Y - my
    C = (w[:, None] * Yc).T @ Xc
    U, sig, Vt = np.linalg.svd(C)
    R = U @ Vt
    Z = Xc @ R.T
    s = float(sig.sum() / max((w * (Z ** 2).sum(1)).sum(), 1e-30))
    return (R, s, mx, my)


def apply_map(X, m):
    R, s, mx, my = m
    return s * ((X - mx) @ R.T) + my


def shape_match(X, Y, w):
    """share of Y's (count-weighted) variance reproduced by X Procrustes-fit onto Y."""
    m = align_to(X, Y, w)
    Z = apply_map(X, m)
    my = m[3]
    return 1 - float((w * ((Z - Y) ** 2).sum(1)).sum()) / max(float((w * ((Y - my) ** 2).sum(1)).sum()), 1e-30)


# [recipe: make_rawcent_align_blog_L2] ---------------------------------------
def _align_halves(z, g, dm, lnum):
    k0, k1 = z[f"h0_{g}_key"], z[f"h1_{g}_key"]
    allk = np.union1d(k0, k1)

    def locate(karr):
        idx = np.searchsorted(karr, allk)
        idxc = np.minimum(idx, len(karr) - 1)
        return idxc, karr[idxc] == allk
    i0, h0 = locate(k0)
    i1, h1 = locate(k1)
    cnt0 = np.where(h0, z[f"h0_{g}_cnt"][i0], 0).astype(np.int64)
    cnt1 = np.where(h1, z[f"h1_{g}_cnt"][i1], 0).astype(np.int64)
    lab = np.zeros((len(allk), 5))
    lab[h0] += z[f"h0_{g}_lab"][i0[h0]]
    lab[h1] += z[f"h1_{g}_lab"][i1[h1]]
    A0 = np.zeros((len(allk), dm)); A1 = np.zeros((len(allk), dm))
    A0[h0] = z[f"h0_{g}_a{lnum}"][i0[h0]].astype(np.float64)
    A1[h1] = z[f"h1_{g}_a{lnum}"][i1[h1]].astype(np.float64)
    base = allk // 4
    band = (allk % 4).astype(np.int64)
    ub, inv = np.unique(base, return_inverse=True)
    tot = np.bincount(inv, weights=(cnt0 + cnt1).astype(np.float64))
    keep = tot[inv] >= MINC_ROW
    return dict(base=base[keep], band=band[keep], cnt0=cnt0[keep],
                cnt1=cnt1[keep], lab=lab[keep], A0=A0[keep], A1=A1[keep])


def _pool_warm(t):
    m = (t["band"] == 3) & ((t["base"] // 256) > WARM_C)
    base = t["base"][m]
    n0 = t["cnt0"][m].astype(np.float64); n1 = t["cnt1"][m].astype(np.float64)
    b0 = t["A0"][m]; b1 = t["A1"][m]; pnl = t["lab"][m, 3]
    ub, inv = np.unique(base, return_inverse=True)
    c0 = np.bincount(inv, weights=n0); c1 = np.bincount(inv, weights=n1)
    dm = b0.shape[1]
    s0 = np.stack([np.bincount(inv, weights=b0[:, d]) for d in range(dm)], 1)
    s1 = np.stack([np.bincount(inv, weights=b1[:, d]) for d in range(dm)], 1)
    psum = np.bincount(inv, weights=pnl)
    ct = c0 + c1
    keep = (ct >= MINC_BIN) & (c0 > 0) & (c1 > 0)
    mean = (s0 + s1)[keep] / ct[keep, None]
    m0 = s0[keep] / c0[keep, None]; m1 = s1[keep] / c1[keep, None]
    return ub[keep], ct[keep], mean, m0, m1, psum[keep] / ct[keep]


_WCSET = None


def wc_ok(base):
    global _WCSET
    if _WCSET is None:
        WC = np.load(os.path.join(HERE, "data", "cache_hazard_wc.npz"))
        _WCSET = {(int(a), int(b)) for a, b in zip(WC["w"], WC["c"])}
    cc = base // 256; wa = base % 256
    return np.array([(int(a), int(b)) in _WCSET for a, b in zip(wa, cc)])
# ----------------------------------------------------------------------------


def load_toy(run, label, lnum=2):
    """a 2-8 / 20-150 toy (cache_rawcent_<run>.npz): skip-warmup (c, w) cells in
    the cells' own count-weighted top-6 PCs, plus thinned raw activations."""
    z = np.load(os.path.join(HERE, "data", f"cache_rawcent_{run}.npz"))
    dm = int(z["d_model"][0])
    ub, w, Wmean, Wm0, Wm1, pm = _pool_warm(_align_halves(z, "cW", dm, lnum))
    good = wc_ok(ub)
    ub, w, Wmean, Wm0, Wm1, pm = ub[good], w[good], Wmean[good], Wm0[good], Wm1[good], pm[good]
    c = (ub // 256).astype(int); wv = (ub % 256).astype(int)
    mu, V, vals = pca(Wmean, w)
    V6 = V[:, :NALIGN]
    ev3 = float(vals[:3].sum() / max(vals.sum(), 1e-30))
    X6 = (Wmean - mu) @ V6
    Xh0 = (Wm0 - mu) @ V6; Xh1 = (Wm1 - mu) @ V6
    mub = (w[:, None] * X6[:, :3]).sum(0) / w.sum()
    sst = float((w[:, None] * (X6[:, :3] - mub) ** 2).sum())
    noise = float((w * ((Xh0[:, :3] - Xh1[:, :3]) ** 2).sum(1) / 4).sum()) / max(sst, 1e-30)
    rc = z["raw_c"].astype(np.int64); rw = z["raw_w"].astype(np.int64)
    rL = z["raw_L"].astype(np.int64); rU = z["raw_U"].astype(np.int64)
    rn = z["raw_n"].astype(np.int64); rp = z["raw_p"].astype(np.float64)
    idx = np.flatnonzero((rn >= 3) & (rc > WARM_C))
    stride = max(1, int(np.ceil(len(idx) / RAW_CAP)))
    sel = idx[::stride]
    Xr6 = (z[f"raw_a{lnum}"][sel].astype(np.float64) - mu) @ V6
    return dict(name=run, label=label + ("" if lnum == 2 else f" · L{lnum}post"), family="u28",
                c=c, w=wv, cnt=w.astype(np.float64), X6=X6, cdims=NALIGN, ev3=ev3, noise=noise, pm=pm,
                raw=dict(c=rc[sel], w=rw[sel], L=rL[sel], U=rU[sel], n=np.minimum(rn[sel], 255),
                         p=rp[sel], X6=Xr6, dims=6))


def load_wctoy(lnum=2):
    """the d32 h4 toy trained on the 1-15 EMPIRICAL task (centroids-only export)."""
    WT = np.load(os.path.join(HERE, "data", "cache_wctoy_6acc0e3e.npz"))
    X6 = WT[f"eric2_L{lnum}_X"].astype(np.float64)
    Xr6 = WT[f"eric2_L{lnum}_Xraw"].astype(np.float64)
    return dict(name="6acc0e3e", label=f"toy d32 h4 · chars 1-15 empirical · L{lnum}post",
                family="emp", c=WT["eric2_c"].astype(int), w=WT["eric2_w"].astype(int),
                cnt=WT["eric2_n"].astype(np.float64), X6=X6, cdims=NALIGN,
                ev3=float(np.sum(WT[f"eric2_L{lnum}_evr"][:3])), noise=None, pm=None,
                raw=dict(c=WT["eric2_raw_c"].astype(np.int64), w=WT["eric2_raw_w"].astype(np.int64),
                         L=WT["eric2_raw_L"].astype(np.int64), U=WT["eric2_raw_U"].astype(np.int64),
                         n=WT["eric2_raw_line"].astype(np.int64), p=np.zeros(len(Xr6)),
                         X6=Xr6, dims=6))


def load_gemma():
    """Gemma-2-9B L15 (raw_vs_centroid_standalone.html export): cells in its own
    centroid-PCA top-6; raw activations known only in the top-3."""
    G = np.load(os.path.join(HERE, "data", "cache_gemma_l15.npz"))
    rawX = G["raw_X"].astype(np.float64)
    X6r = np.zeros((len(rawX), 6)); X6r[:, :3] = rawX
    return dict(name="gemma_l15", label="Gemma-2-9B · L15", family="emp",
                c=G["cen_c"].astype(int), w=G["cen_w"].astype(int),
                cnt=G["cen_n"].astype(np.float64), X6=G["cen_X"].astype(np.float64), cdims=NALIGN,
                ev3=float(G["ev3"]), noise=None, pm=None,
                raw=dict(c=G["raw_c"].astype(np.int64), w=G["raw_w"].astype(np.int64),
                         L=G["raw_L"].astype(np.int64), U=G["raw_U"].astype(np.int64),
                         n=G["raw_line"].astype(np.int64), p=np.zeros(len(rawX)),
                         X6=X6r, dims=3))


def load_gemma_l10():
    """Gemma-2-9B L10 (cache_gemma_l10_frames.npz, extract_gemma_frames.py —
    the L1 partner): cells AND raw activations known only in the centroid-PCA
    top-3 (X_cen_cen, X_raw_cen), so cdims = 3 and the raw dims = 3 too."""
    G = np.load(os.path.join(HERE, "data", "cache_gemma_l10_frames.npz"))
    cen = G["X_cen_cen"].astype(np.float64); rawX = G["X_raw_cen"].astype(np.float64)
    X6 = np.zeros((len(cen), 6)); X6[:, :3] = cen
    X6r = np.zeros((len(rawX), 6)); X6r[:, :3] = rawX
    return dict(name="gemma_l10", label="Gemma-2-9B · L10", family="emp",
                c=G["cen_c"].astype(int), w=G["cen_w"].astype(int),
                cnt=G["cen_n"].astype(np.float64), X6=X6, cdims=3,
                ev3=float(G["cum3_cen_cen"]), noise=None, pm=None,
                raw=dict(c=G["raw_c"].astype(np.int64), w=G["raw_w"].astype(np.int64),
                         L=G["raw_L"].astype(np.int64), U=G["raw_U"].astype(np.int64),
                         n=G["raw_line"].astype(np.int64), p=np.zeros(len(rawX)),
                         X6=X6r, dims=3))


TOY_RUNS = [("c2133e83", "toy c2133e83 · d32 · chars 2-8"),
            ("715c318f", "toy 715c318f · d64 · chars 2-8"),
            ("4847f627", "toy 4847f627 · d8 · chars 2-8")]
