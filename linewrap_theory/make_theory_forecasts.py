# The exact newline forecasts of every (c, w) state, from the predictive-state machine (mss_core.py), for
# both tasks the models come from:
#
#   u28   token lengths 2-8, uniform, widths 20-150     (the toy)
#   emp   token lengths 1-15 at their empirical frequencies in Gemma-2-9B's tokenization of the
#         Gutenberg corpus (data/wc_empirical_plen.json), widths 20-150     (Gemma-2-9B)
#
# For every predictive state s the all-newline schedule v_h(s) = P(the symbol h steps ahead is a newline | s),
# h = 1..256, is v_1 = T_NL 1 and v_h = T_n v_{h-1} (T_n the sum of the token operators). It is pooled to
# the (c, w) states as the occupancy-weighted mean over the predictive states at count c and true width w
# (exact, since forecasts are linear in the belief), keeping states with c >= 10 after the first
# --skip-lines lines of a 512-token context and with mass >= 1e-6. The forecast embedding at horizon D is
# the mass-weighted PCA of the first D columns.
#
# With the trained models' caches present, the script also prints which horizon D the models' centroids
# match best (the "which-D" table); --no-table skips it.
#
# Output: data/cache_mss_forecast_gt_skip3.npz (with --skip-lines 3; the default, 2, writes cache_mss_forecast_gt.npz)
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/make_theory_forecasts.py --skip-lines 3 --rebuild --no-table
# CPU only.
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from mss_core import MssConfig, LinewrapMSS

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSER = os.path.join(HERE, "data")
sys.path.insert(0, HERE)
from blog_sources import (load_toy, load_wctoy, load_gemma, TOY_RUNS,   # noqa: E402
                          align_to, apply_map)

# --skip-lines N (Kyle 2026-10-26: skip the first three lines everywhere, as the trained models' centroids do);
# the default keeps the original cache, any other value writes a _skip<N> file beside it
SKIP_LINES = int(sys.argv[sys.argv.index("--skip-lines") + 1]) if "--skip-lines" in sys.argv else 2
OUT = os.path.join(BROWSER, "cache_mss_forecast_gt.npz" if SKIP_LINES == 2 else f"cache_mss_forecast_gt_skip{SKIP_LINES}.npz")
PL = json.load(open(os.path.join(HERE, "data", "wc_empirical_plen.json")))
p_emp = np.array(PL["p"], float); p_emp /= p_emp.sum()
PROCS = {
    "u28": MssConfig(w0=20, w1=150, tok=tuple(range(2, 9))),
    "emp": MssConfig(w0=20, w1=150, tok=tuple(int(c) for c in PL["chars"]), p=tuple(p_emp.tolist())),
}
SKIP_CHARS, T_CTX, MIN_MASS = 10, 512, 1e-6
D_MAX = 256
D_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]

t0 = time.time()
store = {"d_max": D_MAX}
cells = {}
REBUILD = "--rebuild" in sys.argv or not os.path.exists(OUT)
if not REBUILD:                 # the which-D table alone: reuse the cache
    Z = np.load(OUT)
    for proc in PROCS:
        cells[proc] = (Z[f"{proc}_c"].astype(int), Z[f"{proc}_w"].astype(int),
                       Z[f"{proc}_mass"].astype(np.float64), Z[f"{proc}_HZ"].astype(np.float32))
        print(f"[{proc}] loaded {len(cells[proc][0]):,} cells from cache (pass --rebuild to recompute)")
for proc, cfg in (PROCS.items() if REBUILD else []):
    mss = LinewrapMSS(cfg)
    tlu = mss.tlu.astype(np.float64); t_of = tlu[:, 0].astype(int)
    nm = (~mss.pending) & (t_of >= SKIP_CHARS)
    print(f"[{proc}] MSS: {mss.N:,} states  [{time.time()-t0:.1f}s]", flush=True)
    ones = np.ones(mss.N)
    v = mss.Tx[mss.NL] @ ones
    assert np.allclose(v, mss.chan["P(newline next)"], atol=1e-12)
    HZ = np.empty((mss.N, D_MAX), np.float32)
    HZ[:, 0] = v
    for h in range(1, D_MAX):
        v = mss.Tn @ v
        HZ[:, h] = v
    print(f"[{proc}] schedule to D = {D_MAX}  [{time.time()-t0:.1f}s]", flush=True)
    cw_w, cw_c, cw_m, rows = [], [], [], []
    ncol = t_of.max() + 1
    for w in mss.widths:
        occ, _ = mss.occupancy(int(w), T_CTX, skip_lines=SKIP_LINES)
        occ = occ * nm
        Mw = sp.csr_matrix((occ, (t_of, np.arange(mss.N))), shape=(ncol, mss.N))
        mass_c = np.asarray(Mw.sum(axis=1)).ravel()
        cs = np.flatnonzero(mass_c >= MIN_MASS)
        S = Mw[cs] @ HZ
        rows.append(S / mass_c[cs, None])
        cw_w += [int(w)] * len(cs); cw_c += cs.tolist(); cw_m += mass_c[cs].tolist()
    c = np.array(cw_c); w = np.array(cw_w); m = np.array(cw_m)
    HZC = np.vstack(rows).astype(np.float32)
    print(f"[{proc}] (c,w) cells: {len(c):,}  [{time.time()-t0:.1f}s]", flush=True)
    store[f"{proc}_c"] = c.astype(np.uint8); store[f"{proc}_w"] = w.astype(np.uint8)
    store[f"{proc}_mass"] = m; store[f"{proc}_HZ"] = HZC
    cells[proc] = (c, w, m, HZC)
    del mss, HZ

if REBUILD:
    c_e, w_e = cells["emp"][0], cells["emp"][1]
    FR = np.load(os.path.join(BROWSER, "cache_mss_empirical_frames.npz")) if SKIP_LINES == 2 else None
    assert SKIP_LINES != 2 or (np.array_equal(FR["cen_c"].astype(int), c_e) and np.array_equal(FR["cen_w"].astype(int), w_e)), \
        "emp cell set differs from cache_mss_empirical_frames.npz"
    np.savez_compressed(OUT, **store)
    print(f"wrote {OUT} ({os.path.getsize(OUT)/1e6:.2f} MB)  [{time.time()-t0:.1f}s]", flush=True)
if "--no-table" in sys.argv:     # the cache alone (the which-D table needs the trained models)
    sys.exit(0)


# ---- which D aligns best?
def wpca_scores(X, w, k=6):
    """mass-weighted PCA scores, zero-padded to k columns when D < k."""
    W = w.sum(); mu = (w[:, None] * X).sum(0) / W; Xc = X - mu
    C = (w[:, None] * Xc).T @ Xc / W
    vals, vecs = np.linalg.eigh(C); vecs = vecs[:, ::-1]; vals = vals[::-1]
    S = Xc @ vecs[:, :k]
    if S.shape[1] < k:
        S = np.hstack([S, np.zeros((S.shape[0], k - S.shape[1]))])
    return S, vals


def sm(X, Y, w):
    mp = align_to(X, Y, w); Z = apply_map(X, mp); my = mp[3]
    return 1 - float((w * ((Z - Y) ** 2).sum(1)).sum()) / max(float((w * ((Y - my) ** 2).sum(1)).sum()), 1e-30)


def proc_r2(X, Y, w):
    W = w.sum(); Xc = X - (w[:, None] * X).sum(0) / W; Yc = Y - (w[:, None] * Y).sum(0) / W
    C = (w[:, None] * Yc).T @ Xc; U, sig, Vt = np.linalg.svd(C); Z = Xc @ (U @ Vt).T
    return float(sig.sum() ** 2 / (float((w * (Z ** 2).sum(1)).sum()) * float((w * (Yc ** 2).sum(1)).sum())))


def linear_r2(X, Y, w):
    A = np.column_stack([np.ones(len(X)), X]); sw = np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(A * sw, Y * sw, rcond=None)
    pred = A @ beta; ybar = (w[:, None] * Y).sum(0) / w.sum()
    return 1 - float((w[:, None] * (Y - pred) ** 2).sum()) / float((w[:, None] * (Y - ybar) ** 2).sum())


sources = {"u28": [load_toy(r, lb) for r, lb in TOY_RUNS],
           "emp": [load_gemma(), load_wctoy()]}
print("\nWHICH D: each model's own top-6 centroid PCs against the marginal ground truth of ITS task.")
print("  src->GT = shape-match of the model fit onto the GT (share of GT top-6 variance reproduced;"
      " the widget's number), GT->src the reverse, proc R2 symmetric, lin R2 = 6 PCs -> GT top-3.")
summary = []
for proc in ("u28", "emp"):
    c, w, m, HZC = cells[proc]
    keyidx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(c, w))}
    gt_cache = {}
    for D in D_GRID:
        gt6, vals = wpca_scores(HZC[:, :D].astype(np.float64), m, 6)
        gt_cache[D] = (gt6, float(vals[:3].sum() / vals.sum()))
    for S in sources[proc]:
        idx = np.array([keyidx.get((int(a), int(b)), -1) for a, b in zip(S["c"], S["w"])])
        sel = np.flatnonzero(idx >= 0)
        print(f"\n[{proc}] {S['label']}: shared cells {len(sel):,}/{len(S['c']):,}")
        print(f"{'D':>4s} {'GT top3':>7s} {'src->GT':>8s} {'GT->src':>8s} {'proc R2':>8s} {'lin R2':>7s}")
        best = None
        for D in D_GRID:
            gt6, ev3 = gt_cache[D]
            Y = gt6[idx[sel]]; Xs = S["X6"][sel]; ws = S["cnt"][sel]
            a, b, r, l = sm(Xs, Y, ws), sm(Y, Xs, ws), proc_r2(Xs, Y, ws), linear_r2(Xs, Y[:, :3], ws)
            print(f"{D:>4d} {ev3:>7.3f} {a:>8.3f} {b:>8.3f} {r:>8.3f} {l:>7.3f}", flush=True)
            if best is None or a > best[1]:
                best = (D, a)
        summary.append((proc, S["label"], best))
print("\nbest src->GT shape-match per model:")
for proc, lb, (D, a) in summary:
    print(f"  [{proc}] {lb}: D = {D} ({a:.3f})")
print(f"done  [{time.time()-t0:.1f}s]")
