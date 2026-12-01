# The forecast embeddings of the line-wrap task at every horizon D: for each (c, w) state its coordinates
# and its next-newline and all-newline forecast vectors from the predictive-state machine (mss_core.py),
# pooled with the occupancy weights of a 512-token context after the first --skip-lines lines, and their
# mass-weighted principal components at a ladder of horizons. The result is written as a self-contained
# explorer page whose inlined payload make_figure_data.py reads (data_forecast.json, figure 24).
#
# Presets: small (token lengths 2-6, widths 20-35) and big (token lengths 2-8, widths 20-150; the post).
#
# Output: data/linewrap_blog_explorer_big_skip3.html (preset big, --skip-lines 3), and a reference JSON of
# its numbers beside it.
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/make_forecast_embeddings.py big --skip-lines 3
# CPU only.
#
# Notes kept from the original script:
#   Build the BLOG editions of the register-vs-forecast explorer — stripped to
#   the behaviors the draft's "Register distance and forecast distance" section
#   demonstrates,
#   with a dense (live-feeling) horizon slider and a small payload (no pairwise
#   distance shipping; embeddings are precomputed per stop and procrustes-aligned
#   so the slider morphs).
#
#       uv run --project linewrap_theory linewrap_theory/make_forecast_embeddings.py small
#       uv run --project linewrap_theory linewrap_theory/make_forecast_embeddings.py big
#
#   small  -> linewrap_blog_explorer.html      tok 2-6,  w 20-35
#   big    -> linewrap_blog_explorer_big.html  tok 2-8,  w 20-150
#
#   CELLS-ONLY and NEWLINE-ONLY (2026-09-11, Kyle): each edition ships the
#   (c, w) cells alone — one point per (position c, true width w), its
#   forecast the exact occupancy-weighted average of its member belief
#   states' forecasts — and the displayed geometry is the occupancy-weighted
#   PCA(3) fitted on the cells' own forecast vectors (the pool-then-project
#   route of the trained-model centroid analyses; Euclidean displayed
#   distances). The observable is fixed by the task (newlines), so the
#   statistics are: per-step marginal newline probabilities and the
#   next-newline law (censored first passage; its bounded support makes the
#   deepest stop the complete law — a true infinity, no convention).
#   State-level censuses and tie ladders are still computed as build
#   anchors; no per-state data ships. Removed along the way, in order: MDS
#   layouts, the raw belief states, the full-output observable, and
#   (2026-09-15, Kyle) the joint newline-placement statistic and the
#   discounted-gamma horizon mode — each so the explorers encode exactly the
#   objects the text defines. The horizon is the draft's hard depth D
#   (h-th entry = h steps ahead, h = 1..D). The descriptive text (h1, .sub,
#   .foot) is still generated but hidden by CSS: the post's prose and
#   caption carry it.
#
#   Both ship: per-stop cell embeddings (uint16-packed), class-ladder stats
#   (state-level anchors), and member-mean channels. Controls: statistic,
#   horizon slider, color (chars remaining on a log scale, P(newline next),
#   c, true width w, and Eric's progress × width map — the same ericColor as
#   the activation widgets, over this edition's own width range), range
#   filters.
#
#   Shares the computation recipes of make_merge_explorer.py (which stays the
#   research tool); duplicated pieces are marked  # [recipe: make_merge_explorer].
#   Writes blog_<preset>_reference.json for validate_blog_explorer.mjs.
import base64
import json
import os
import sys
from collections import Counter

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mss_core import MssConfig, LinewrapMSS  # noqa: E402
from predictive_geometry import (            # noqa: E402
    backward_span, equivalence_census, doomed_seed_pairs)

HERE = os.path.dirname(os.path.abspath(__file__))
PRESET = sys.argv[1] if len(sys.argv) > 1 else "small"
# --skip-lines N (Kyle 2026-10-26: skip the first three lines everywhere, as the trained models' centroids do);
# the default keeps the original edition, any other value writes a _skip<N> page beside it
SKIP_LINES = int(sys.argv[sys.argv.index("--skip-lines") + 1]) if "--skip-lines" in sys.argv else 1
assert PRESET in ("small", "big", "big15", "big18"), PRESET

if PRESET == "small":
    CFG = MssConfig(w0=20, w1=35, tok=(2, 3, 4, 5, 6))
    # dense stop ladder so the deep-horizon transition is smooth
    # (Kyle 2026-09-11: more stops between k = 128 and k = 192;
    # 2026-09-15: denser 32–256 and extended to D = 512)
    DENSE = list(range(1, 33)) + [36, 40, 44, 48, 56, 64, 72, 80, 96, 112,
                                  128, 144, 160, 176, 192, 208, 224, 240,
                                  256, 320, 384, 448, 512]
    # newline-only editions (2026-09-11): the observable is fixed by the
    # task, so the metrics are the newline statistics — per-step marginals
    # and the next-newline law (censored first passage; its support bound
    # 17 is the complete law, asserted against HAZ_T). The joint
    # newline-placement statistic was dropped 2026-09-15 (Kyle: it was
    # not helping the narrative); its census is still computed as an anchor.
    KS = {"marg_nl": DENSE,
          "next_nl": list(range(1, 18))}
    HAS_INF = {"marg_nl": True, "next_nl": True}
    # discounted-gamma horizon mode dropped 2026-09-15 (Kyle): hard
    # horizon only. An empty grid ships no gemb blocks (validator-checked).
    GAMMAS = []
    CARD_H = 512                 # cards reach the deepest marginal stop
    OUT = "linewrap_blog_explorer.html"
    EXPECT = dict(hazard_classes=176, joint_full_inf_pairs=16)
elif PRESET == "big":
    CFG = MssConfig(w0=20, w1=150, tok=(2, 3, 4, 5, 6, 7, 8))
    # joint statistic and discounted-gamma mode dropped 2026-09-15 (Kyle);
    # extra D stops added the same day
    KS = {"marg_nl": list(range(1, 17)) + [18, 20, 22, 24, 26, 28, 32, 36,
                                           40, 44, 48, 56, 64, 72, 80, 96,
                                           112, 128],
          "next_nl": list(range(1, 17)) + [18, 20, 22, 24, 28, 32, 40, 48,
                                           56, 64, 75]}
    HAS_INF = {"marg_nl": False, "next_nl": True}
    GAMMAS = []
    CARD_H = 128           # marginal ladder widens to D = 128 (2026-09-15)
    OUT = "linewrap_blog_explorer_big.html"
    EXPECT = dict(hazard_classes=1140, hazard_largest=392, marg_nl_k1=39)
elif PRESET == "big18":  # tokens 1-8, uniform, widths 20-150: the task of the 1-8 toy (run 26f44379, 2026-10-21)
    CFG = MssConfig(w0=20, w1=150, tok=tuple(range(1, 9)))
    KS = {"marg_nl": list(range(1, 17)) + [18, 20, 22, 24, 26, 28, 32, 36,
                                           40, 44, 48, 56, 64, 72, 80, 96,
                                           112, 128],
          "next_nl": list(range(1, 17)) + [18, 20, 22, 24, 28, 32, 40, 48,
                                           56, 64, 80, 96, 112, 128, 150]}
    HAS_INF = {"marg_nl": False, "next_nl": True}
    GAMMAS = []
    CARD_H = 128
    OUT = "linewrap_blog_explorer_big18.html"
    EXPECT = {}            # no verified anchors yet for this task
else:                    # big15 — a length-1 token fills in the c-lattice
    CFG = MssConfig(w0=20, w1=150, tok=tuple(range(1, 16)))
    # extra D stops added 2026-09-15 (Kyle)
    KS = {"marg_nl": list(range(1, 17)) + [18, 20, 22, 24, 28, 32, 40, 48,
                                           56, 64, 72, 80, 96, 112, 128],
          "next_nl": list(range(1, 17)) + [18, 20, 22, 24, 28, 32, 40, 48,
                                           56, 64, 80, 96, 112, 128, 150]}
    HAS_INF = {"marg_nl": False, "next_nl": True}
    # discounted-gamma mode dropped 2026-09-15 (Kyle): hard horizon only
    GAMMAS = []
    CARD_H = 128           # marginal ladder widens to D = 128 (2026-09-15)
    OUT = "linewrap_blog_explorer_big15.html"
    # verified in the huge150 research build: hazard census 2,040 classes
    # (largest 131); newline-marginal k = 1 -> 102 classes under uniform p;
    # zero gluings, and the newline marginal resolves EVERY state into a
    # singleton by k = 32
    EXPECT = dict(hazard_classes=2040, hazard_classes_tol=2,
                  hazard_largest=131, marg_nl_k1=102,
                  marg_nl_singleton_k=32)

MDS_DIM = 3
HAZ_Q = 65535

# ------------------------------------------------------------ enumerate
# [recipe: make_merge_explorer] post-first-newline reachability, normal mode
print(f"[{PRESET}] enumerating ...")
mss = LinewrapMSS(CFG)
succ = [[] for _ in range(mss.N)]
nl_targets = set()
for s in mss.states:
    i = mss.idx[s]
    for x, _, ns in mss.successors(s):
        succ[i].append(mss.idx[ns])
        if x == mss.NL:
            nl_targets.add(mss.idx[ns])
vis = np.zeros(mss.N, bool)
stack = list(nl_targets)
for j in stack:
    vis[j] = True
while stack:
    i = stack.pop()
    for j in succ[i]:
        if not vis[j]:
            vis[j] = True
            stack.append(j)
keep_mask = vis & ~mss.pending.astype(bool)
keep = np.flatnonzero(keep_mask)
NK = len(keep)
print(f"  N = {mss.N} total; kept = {NK:,}")

tK = mss.tlu[keep, 0].astype(int)
LK = mss.tlu[keep, 1].astype(int)
UK = mss.tlu[keep, 2].astype(int)
c_min = min(CFG.tok)
HAZ_T = int((UK - tK).max()) // c_min + 1
print(f"  next-newline support bound T = {HAZ_T} (anchor only)")

METRICS = list(KS.keys())

# ---------------------------------------------------- next-newline anchor
# first_passage: F[s, h] = P(first newline exactly at step h+1 | s);
# support ends at HAZ_T. The observable is no longer shipped (2026-09-01,
# it confused more than it showed) — this stays only to anchor each build
# against the verified censuses.
print("next-newline (first-passage) laws (anchor only) ...")
fp = mss.first_passage(HAZ_T)[keep]            # (NK, HAZ_T) float64
assert np.allclose(fp.sum(axis=1), 1.0, atol=1e-9), "support bound violated"
assert np.allclose(fp[:, 0], mss.chan["P(newline next)"][keep], atol=1e-12)


# ------------------------------------------------------------ cards
# newline-marginal schedule v_h(s) = P(newline at step h | s) = the newline
# column of the forecast card, computed on its own (the card's T_n sweep,
# one column instead of the whole alphabet — the full card is never used
# here, and at depth 128 it would cost ~1.3 GB for the 1-15 edition). Same
# float64 sweep + float32 storage as mss.card, so the class ladders and the
# EXPECT anchors are bit-for-bit what the card route produced (2026-09-15).
print(f"newline-marginal schedule to H = {CARD_H} ...")
_v = mss.emis[:, mss.NL].copy()
_sched = np.empty((mss.N, CARD_H), dtype=np.float32)
for _h in range(CARD_H):
    _sched[:, _h] = _v
    _v = mss.Tn @ _v
nl_sched = _sched[keep].astype(np.float64)            # (NK, H)
del _sched, _v
NL = int(mss.NL)

# ------------------------------------------------------------ tie machinery
# Exact-tie classes per metric per stop are computed on the FULL kept set,
# INSIDE each preset branch, from the same arithmetic as that preset's
# displayed geometry: small uses the integer (uint8 card / uint16 law)
# routes that the distances use; big uses the float64 round-12 convention
# of the forecast-big family, with streaming refinement to keep the class
# ladders monotone.


def refine(labels, col):
    _, out = np.unique(
        np.stack([labels, np.unique(col, return_inverse=True)[1]], axis=1),
        axis=0, return_inverse=True)
    return out


def stats_of(labels):
    cnt = Counter(labels.tolist())
    return dict(nClasses=len(cnt), largest=max(cnt.values()))


LABELS = {}                                    # metric -> {k: labels}

# --------------------------------------------------- cells (built first)
# CELLS-ONLY editions (2026-09-11, Kyle): the blog widgets encode only the
# (c, w) centroids — the objects the writeup reasons about. The cells are
# built first and every displayed geometry is computed ON them: a cell's
# forecast is the exact occupancy-weighted average of its member states'
# forecasts (exact by linearity of forecasts in the belief), and the
# PCA(3) is fitted on the cells' own forecast vectors, occupancy-weighted
# — the same pool-then-project route the trained-model centroid analyses
# use. State-level censuses and tie ladders are still computed below as
# build anchors; no per-state data ships.
# [recipe: make_merge_explorer] (c, w) bins = exact truth x MSS occupancy,
# ctx 512, first line skipped.
print(f"(c, w) cells: exact occupancy (T_ctx=512, first {SKIP_LINES} line(s) skipped) ...")
bins = []
for w in mss.widths:
    occ_n, _ = mss.occupancy(int(w), T_ctx=512, skip_lines=SKIP_LINES)
    occk = occ_n[keep]
    for c in np.unique(tK):
        mask = (tK == c) & (occk > 1e-15)
        tot = float(occk[mask].sum())
        if tot <= 1e-12:
            continue
        idxs = np.flatnonzero(mask)
        bins.append((int(c), int(w), tot, idxs, occk[mask] / tot))
bins.sort(key=lambda b: (b[1], b[0]))          # by (w, c): polyline order
NC = len(bins)
print(f"  {NC} (c, w) cells")
_rows = np.concatenate([np.full(len(b[3]), q) for q, b in enumerate(bins)])
_cols = np.concatenate([b[3] for b in bins])
_vals = np.concatenate([b[4] for b in bins])
P_pool = sp.csr_matrix((_vals, (_rows, _cols)), shape=(NC, NK))
CW_WTS = np.array([b[2] for b in bins])        # occupancy mass per cell


def pool(X):
    return P_pool @ X


# ------------------------------------------------------------ tie ladders
# state-level verification anchors (float64 round-12 for marginals, exact
# random projections for joints) — computed on the full kept set, shipped
# only as summary stats
print("tie ladders (float64, round-12, streaming refinement) ...")
LABELS["marg_nl"] = {}
lab = np.zeros(NK, dtype=np.int64)
nl64 = np.round(nl_sched, 12)
for h in range(max(KS["marg_nl"])):
    lab = refine(lab, nl64[:, h])
    if (h + 1) in KS["marg_nl"]:
        LABELS["marg_nl"][h + 1] = lab.copy()
# next-newline law ladder — same rounding convention as the census
# anchor (uint16 quantization in the small case, round-12 at scale), so
# the deepest stop's class count equals the census exactly
LABELS["next_nl"] = {}
lab = np.zeros(NK, dtype=np.int64)
fpq = (np.round(fp * HAZ_Q) if PRESET == "small" else np.round(fp, 12))
for h in range(HAZ_T):
    lab = refine(lab, fpq[:, h])
    if (h + 1) in KS["next_nl"]:
        LABELS["next_nl"][h + 1] = lab.copy()
del fpq

# -------------------------------------------- pooled features + weighted PCA
print("pooled forecast features + occupancy-weighted PCA(3) per stop ...")


def pca3_cells(C, wts=CW_WTS):
    # occupancy-weighted PCA fitted on the cells' own forecast vectors;
    # each cell is drawn at its own projection onto the top directions
    wn = wts / wts.sum()
    mu = wn @ C
    Cc = C - mu
    A = np.sqrt(wn)[:, None] * Cc
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    d = min(MDS_DIM, S.size)
    X = np.zeros((C.shape[0], MDS_DIM), dtype=np.float64)
    X[:, :d] = Cc @ Vt[:d].T
    return X


def align(X, ref):
    if ref is None:
        return X
    U, _, Vt = np.linalg.svd(X.T @ ref)
    return X @ (U @ Vt)


nl_cells = pool(nl_sched)                                      # (NC, H)
FPC = pool(fp)                             # (NC, HAZ_T) next-newline law

# joint features: one DFS per joint observable collects the exact law of
# the next d symbols for every d up to the wall — one column per word,
# P(word | s) = (T_{x1} ... T_{xd} 1)(s), pooled to the cells as it is
# produced (a cell's word probability = occupancy-weighted member mean,
# exact by linearity) — plus 8 exact float64 random projections per depth
# at STATE level, streaming-refined into the tie ladders so the class
# counts stay monotone.
JOINT_OPS = {"joint_full": list(mss.Tx),
             "joint_nl": [mss.Ttok, mss.Tx[mss.NL]]}
JC = {}
rng_proj = np.random.default_rng(1)
for m in [m for m in JOINT_OPS if m in KS]:
    ops, K = JOINT_OPS[m], KS[m][-1]
    sizes = [len(ops) ** d for d in range(1, K + 1)]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    C = np.empty((NC, int(offs[-1])), dtype=np.float32)
    dep = np.repeat(np.arange(1, K + 1), sizes)
    acc = [np.zeros((NK, 8)) for _ in range(K)]
    fill = offs[:-1].tolist()

    def rec(u, depth, ops=ops, K=K, C=C, acc=acc, fill=fill):
        for T in ops:
            v = T @ u
            vk = v[keep]
            C[:, fill[depth]] = P_pool @ vk
            fill[depth] += 1
            acc[depth] += vk[:, None] * rng_proj.standard_normal(8)
            if depth + 1 < K:
                rec(v, depth + 1)

    print(f"  {m}: DFS over {int(offs[-1])} words to depth {K} "
          "(pooled to cells) ...")
    rec(np.ones(mss.N), 0)
    assert fill == offs[1:].tolist()
    JC[m] = dict(C=C, dep=dep, offs=offs)
    LABELS[m] = {}
    lab = np.zeros(NK, dtype=np.int64)
    for d in range(1, K + 1):
        a = np.round(acc[d - 1], 10)
        for j in range(8):
            lab = refine(lab, a[:, j])
        if d in KS[m]:
            LABELS[m][d] = lab.copy()


def features_cells(m, k):
    if m == "marg_nl":
        return nl_cells[:, :k]
    if m == "next_nl":
        # the censored law: offsets 1..k plus the not-yet-within-k mass
        head = FPC[:, :k]
        return np.hstack([head, 1.0 - head.sum(axis=1, keepdims=True)])
    blk = JC[m]                     # joint stop k: length-k words only
    return blk["C"][:, blk["offs"][k - 1]:blk["offs"][k]]


CW_EMB, CW_GEMB = {}, {}
for m in METRICS:
    CW_EMB[m], prev = {}, None
    for k in KS[m]:
        X = align(pca3_cells(features_cells(m, k)), prev)
        CW_EMB[m][k] = X
        prev = X
    print(f"  {m}: {len(KS[m])} stops done")
    # discounted gamma: per-offset blocks at weight sqrt((1-g) g^(h-1)),
    # tail-completed at the deepest offset so the squared norm is the
    # discounted sum. At g = 0 the weights are (1, 0, 0, ...), so the
    # formula evaluates to the k = 1 stop exactly and the embedding is
    # reused; every g > 0 stop (through 0.99, ~100-step lookahead) is
    # computed through the same formula — no conventional endpoint
    # (the old gamma = 1 stop, dropped 2026-09-11, silently showed the
    # deepest hard-k picture instead of anything the formula defines;
    # that geometry belongs to the hard-k slider under its own name).
    CW_GEMB[m] = {0.0: CW_EMB[m][KS[m][0]]}
    K = KS[m][-1]
    base = features_cells(m, K)
    prev = CW_EMB[m][KS[m][-1]]
    for g in sorted((g for g in GAMMAS if g > 0.0), reverse=True):
        if m == "marg_nl":
            wts = np.sqrt((1.0 - g) * g ** np.arange(K))
            Fg = np.hstack([base * wts[None, :],
                            np.sqrt(g ** K) * base[:, -1:]])
        elif m == "next_nl":
            law = base[:, :K]       # drop the zero censor column at k = K
            wts = np.sqrt((1.0 - g) * g ** np.arange(K))
            Fg = np.hstack([law * wts[None, :],
                            np.sqrt(g ** K) * law[:, -1:]])
        else:                       # joints: per-depth block weights
            blk = JC[m]
            wd = np.sqrt((1.0 - g)
                         * g ** (blk["dep"] - 1.0)).astype(np.float32)
            Fg = np.hstack([blk["C"] * wd[None, :],
                            np.float32(np.sqrt(g ** K))
                            * blk["C"][:, blk["offs"][K - 1]:]])
        X = align(pca3_cells(Fg), prev)
        CW_GEMB[m][g] = X
        prev = X
    print(f"  {m}: {len(GAMMAS)} gammas done")

# ------------------------------------------------------------ shared frame
# Each metric's chain is procrustes-aligned internally; also align every
# chain to ONE shared frame (the marginal newline geometry at its deepest
# stop), so switching statistic or observable in the widget never
# re-orients the cloud — differences left on screen are real geometry.
_ref_frame = CW_EMB["marg_nl"][KS["marg_nl"][-1]]
for _m in METRICS:
    _U, _, _Vt = np.linalg.svd(CW_EMB[_m][KS[_m][-1]].T @ _ref_frame)
    _R = _U @ _Vt
    for _k in KS[_m]:
        CW_EMB[_m][_k] = CW_EMB[_m][_k] @ _R
    for _g in list(CW_GEMB[_m]):
        CW_GEMB[_m][_g] = CW_GEMB[_m][_g] @ _R

# small edition: exact infinite-horizon censuses (verification anchors —
# every census pair must be an exact tie at each metric's deepest stop)
if PRESET == "small":
    print("infinite-horizon censuses ...")
    ones = np.ones(mss.N)
    cen = {}
    cen["joint_full"] = equivalence_census(mss, span=backward_span(mss))
    assert ({(i, j) for i, j, _ in cen["joint_full"]["pairs"]}
            == doomed_seed_pairs(mss))
    cen["joint_nl"] = equivalence_census(
        mss, span=backward_span(mss, ops=[mss.Ttok, mss.Tx[mss.NL]]))
    cen["marg_full"] = equivalence_census(
        mss, span=backward_span(mss, ops=[mss.Tn],
                                seeds=[ones] + [Tx @ ones for Tx in mss.Tx]))
    cen["marg_nl"] = equivalence_census(
        mss, span=backward_span(mss, ops=[mss.Tn],
                                seeds=[ones, mss.Tx[mss.NL] @ ones]))
    INF_LAB = {}
    kidx = {int(i_): q for q, i_ in enumerate(keep)}
    for m in cen:
        lab = cen[m]["labels"][keep]
        INF_LAB[m] = np.unique(lab, return_inverse=True)[1]
        if m not in KS:             # anchors only (full-output censuses)
            continue
        deep = LABELS[m][KS[m][-1]]
        for i, j, _ in cen[m]["pairs"]:
            if keep_mask[i] and keep_mask[j]:
                assert deep[kidx[i]] == deep[kidx[j]], (m, i, j)
    n_glue = sum(1 for i, j, _ in cen["joint_full"]["pairs"]
                 if keep_mask[i] and keep_mask[j])
    assert n_glue == EXPECT["joint_full_inf_pairs"], n_glue

# ------------------------------------------------------------ expectations
# next-newline census: build anchor only (the observable is not shipped)
hzr = (np.round(fp * HAZ_Q).astype(np.int64) if PRESET == "small"
       else np.round(fp, 12))
_, hz_lab = np.unique(hzr, axis=0, return_inverse=True)
hz_final = stats_of(hz_lab)
print(f"next-newline census (anchor): {hz_final['nClasses']} classes "
      f"(largest {hz_final['largest']})")
assert KS["next_nl"][-1] == HAZ_T, (KS["next_nl"][-1], HAZ_T)
assert stats_of(LABELS["next_nl"][HAZ_T]) == hz_final
if "hazard_classes" in EXPECT:
    # At scale the census count is a float64 round-1e-12 convention, and
    # borderline pairs (uniform token products fall below 1e-12 within a
    # dozen offsets) can drift by a class or two across computation routes
    # — the documented tie-label gotcha. Tolerance is 0 wherever the
    # census is exactly backed (the small case), ±2 where it is not.
    tol = EXPECT.get("hazard_classes_tol", 0)
    assert abs(hz_final["nClasses"] - EXPECT["hazard_classes"]) <= tol, \
        hz_final
if "hazard_largest" in EXPECT:
    assert hz_final["largest"] == EXPECT["hazard_largest"], hz_final
if "marg_nl_k1" in EXPECT:
    got = stats_of(LABELS["marg_nl"][1])["nClasses"]
    assert got == EXPECT["marg_nl_k1"], got
if "marg_nl_singleton_k" in EXPECT:
    got = stats_of(LABELS["marg_nl"][EXPECT["marg_nl_singleton_k"]])
    assert got["nClasses"] == NK and got["largest"] == 1, got
for m_, want in EXPECT.get("k1_classes", {}).items():
    got = stats_of(LABELS[m_][1])["nClasses"]
    assert got == want, (m_, got, want)

# ------------------------------------------------------------ payload
print("packing payload ...")


def pack16(X):
    lo = X.min(axis=0)
    span = np.maximum(X.max(axis=0) - lo, 1e-12)
    q = np.round((X - lo) / span * 65535).astype(np.uint16)
    return dict(lo=np.round(lo, 6).tolist(),
                scale=np.round(span / 65535, 10).tolist(),
                b=base64.b64encode(q.tobytes()).decode())


# cells-only payload: no per-state arrays, no per-state tie labels.
# Cell channels are occupancy-weighted member means (for forecast
# quantities this equals the cell's own forecast, by linearity).
CHDEFS = [("chars remaining", "chars remaining E[w]-t"),
          ("P(newline next)", "P(newline next)"),
          ("c (chars into line)", "t (chars into line)")]
cw_chan = {lb: np.round(pool(mss.chan[key][keep]), 4).tolist()
           for lb, key in CHDEFS}

emb_pack, gemb_pack, lab_stats = {}, {}, {}
for m in METRICS:
    emb_pack[m] = [pack16(CW_EMB[m][k]) for k in KS[m]]
    gemb_pack[m] = [pack16(CW_GEMB[m][g]) for g in GAMMAS]
    lab_stats[m] = [stats_of(LABELS[m][k]) for k in KS[m]]

payload = dict(
    preset=PRESET,
    config=dict(w0=CFG.w0, w1=CFG.w1, tok=list(CFG.tok)),
    N=NK,
    metrics=METRICS, ks=KS,
    gammas=GAMMAS,
    labelStats=lab_stats,
    cw=dict(c=[b[0] for b in bins], w=[b[1] for b in bins],
            weight=[round(b[2], 12) for b in bins],
            emb=emb_pack, gemb=gemb_pack, chan=cw_chan),
)

ref = dict(preset=PRESET, config=payload["config"], N=NK,
           metrics=METRICS, ks=KS, hazT=HAZ_T, hazardCensus=hz_final,
           gammas=GAMMAS,
           labelStats=lab_stats,
           hasInf=HAS_INF,
           inf={**({m: stats_of(INF_LAB[m]) for m in INF_LAB}
                   if PRESET == "small" else {}),
                "next_nl": hz_final},
           nCells=NC)
ref_name = f"blog_{PRESET}_reference.json" if SKIP_LINES == 1 else f"blog_{PRESET}_skip{SKIP_LINES}_reference.json"
with open(os.path.join(HERE, "data", ref_name), "w") as f:
    json.dump(ref, f)
print(f"wrote {ref_name}")

# ------------------------------------------------------------ HTML
SUB_SMALL = (
    "The (c, w) cells of the small mixture, embedded two ways. "
    "<b>Left:</b> each cell at its register values — position c on the "
    "line, true width w of the document: the register view. "
    "<b>Right:</b> the forecast embedding: each cell's exact newline "
    "forecast as coordinates, projected onto the directions of largest "
    "variance (occupancy-weighted PCA), so displayed distances are "
    "Euclidean distances between forecasts. Each cell averages the "
    "belief states a width-w document occupies when it is c characters "
    "into a line, weighted by how often it visits them; by linearity the "
    "cell's forecast is exactly the average of its members'. The "
    "<b>statistic</b> control chooses the per-step marginal newline "
    "probabilities or the next-newline probabilities (the probability that "
    "the current line ends exactly h steps ahead, censored at the horizon; "
    "its support is bounded, so the deepest stop holds the complete "
    "distribution). The slider sets the horizon D. Color by "
    "<b>chars remaining</b> and set the statistic to <b>next newline</b> "
    "to see the per-width traces of cells merge into a single trace "
    "ordered by room left.")

SUB_BIG = (
    f"The mixture at full scale (token lengths {CFG.tok[0]}&ndash;"
    f"{CFG.tok[-1]}, widths {CFG.w0}&ndash;{CFG.w1}; {NK:,} belief "
    "states pooled into the (c, w) cells shown). <b>Left:</b> each cell "
    "at its register values (position c, true width w). <b>Right:</b> "
    "the exact newline forecast as coordinates, projected onto the "
    "directions of largest variance (occupancy-weighted PCA). The "
    "<b>statistic</b> control chooses the per-step marginal newline "
    "probabilities or the next-newline probabilities (the probability that "
    "the current line ends exactly h steps ahead, censored at the horizon; "
    "the deepest stop holds the complete distribution). The slider "
    "sets the horizon D. Color by <b>chars "
    f"remaining</b> to watch the {CFG.w1 - CFG.w0 + 1} per-width "
    "families of cells merge onto a single trace ordered by room left.")


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
 :root{
   --ink:#1a1a1a; --muted:#6b6b6b; --faint:#9a9a9a;
   --rule:#e5e3df; --tint:#faf8f4;
   --ui:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
   --mono:ui-monospace,"SF Mono",Menlo,Monaco,monospace;
 }
 html,body{margin:0;padding:0;background:#fff;}
 body{font-family:var(--ui);color:var(--ink);padding:14px 18px 10px;}
 h1{font-size:17px;font-weight:650;margin:0 0 2px;letter-spacing:-0.01em;}
 h1 .cfg{font-size:11.5px;font-weight:500;color:var(--muted);margin-left:8px;}
 .sub{color:var(--muted);font-size:12.5px;line-height:1.55;margin:2px 0 10px;max-width:1080px;}
 .sub b{color:var(--ink);font-weight:600;}
 .toolbar{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:flex-end;
   border:1px solid var(--rule);border-radius:8px;background:var(--tint);
   padding:8px 12px 9px;margin:0 0 10px;}
 .group{display:flex;flex-direction:column;gap:3px;}
 .group>label{font-size:10px;text-transform:uppercase;letter-spacing:.06em;
   color:var(--muted);font-weight:600;}
 .inline{display:flex;align-items:center;gap:7px;}
 input[type=range]{accent-color:var(--ink);width:210px;height:18px;margin:0;}
 input[type=checkbox],input[type=radio]{accent-color:var(--ink);margin:0;}
 select{font-family:var(--ui);font-size:12.5px;color:var(--ink);
   border:1px solid var(--rule);border-radius:6px;background:#fff;padding:3px 6px;}
 .val{font-family:var(--mono);font-size:11.5px;color:var(--ink);min-width:7em;
   font-variant-numeric:tabular-nums;}
 .count{margin-left:auto;align-self:center;font-size:12px;color:var(--muted);
   font-variant-numeric:tabular-nums;white-space:nowrap;}
 .count b{color:var(--ink);font-weight:600;}
 details.more{margin:0 0 10px;}
 details.more>summary{font-size:11px;text-transform:uppercase;letter-spacing:.06em;
   color:var(--muted);font-weight:600;cursor:pointer;user-select:none;padding:1px 2px;}
 details.more>div{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:flex-end;
   border:1px solid var(--rule);border-radius:8px;padding:8px 12px 9px;margin-top:6px;}
 .dual{display:inline-block;position:relative;width:150px;height:18px;vertical-align:middle;}
 .dual input[type=range]{position:absolute;left:0;top:0;width:100%;height:18px;margin:0;
   -webkit-appearance:none;appearance:none;background:none;pointer-events:none;}
 .dual input[type=range]::-webkit-slider-runnable-track{background:none;}
 .dual input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;appearance:none;
   pointer-events:auto;width:13px;height:13px;margin-top:2.5px;border-radius:50%;
   background:var(--ink);border:2px solid #fff;box-shadow:0 0 0 1px var(--rule);cursor:pointer;}
 .dual input[type=range]::-moz-range-track{background:none;}
 .dual input[type=range]::-moz-range-thumb{pointer-events:auto;width:10px;height:10px;
   border-radius:50%;background:var(--ink);border:2px solid #fff;cursor:pointer;}
 .dual .track{position:absolute;left:0;right:0;top:8px;height:3px;border-radius:2px;
   background:var(--rule);}
 .dual .sel{position:absolute;top:8px;height:3px;border-radius:2px;background:var(--ink);opacity:.5;}
 button.ghost{font-family:var(--ui);font-size:12px;border:1px solid var(--rule);
   border-radius:6px;background:#fff;color:var(--ink);padding:3.5px 10px;cursor:pointer;}
 button.ghost:hover{border-color:var(--ink);}
 .panelheads{display:flex;max-width:100%;}
 .panelheads div{flex:1;font-size:11px;text-transform:uppercase;letter-spacing:.05em;
   color:var(--muted);font-weight:600;text-align:center;}
 #plot{width:100%;height:600px;}
 .foot{color:var(--faint);font-size:11px;margin-top:6px;line-height:1.5;max-width:1080px;}
 /* blog editions (2026-09-15, Kyle): the descriptive text and instructions
    are hidden — the post's prose and caption carry them. Delete this rule
    to show the title, summary, and footnote again. */
 h1,.sub,.foot{display:none;}
 /* figure mode (?fig=1, 2026-09-22): print styling for static captures — no
    controls, captions as panel heads, white scenes, larger type; state via
    ?stat=marg|next &D=<stop> &color=rem|pnl|c|w|eric &cam1= &cam2= */
 body.fig{padding:14px 18px 10px;font-family:"STIXGeneral","STIX Two Text","Times New Roman",Times,serif;}
 body.fig .toolbar,body.fig details.more,body.fig .count{display:none;}
 body.fig #plot{height:640px;}
 /* paper type scale (Kyle 2026-09-23): 1 CSS px of a 2x capture at 6.5 in ≈ 0.31 pt */
 body.fig .panelheads div{font-size:30px;text-transform:none;letter-spacing:0;color:var(--ink);
   font-weight:500;text-align:left;padding-left:8px;line-height:1.3;margin-bottom:8px;}
 body.fig .panelheads b{font-weight:750;}
 body.fig .panelheads .lt{font-weight:800;margin-right:12px;}
</style>
</head>
<body>
<h1>__H1__<span class="cfg">__CFGLABEL__</span></h1>
<div class="sub">__SUB__</div>
<div class="toolbar">
  <div class="group" id="statgroup"><label>statistic</label>
    <div class="inline">
      <label class="inline" style="font-size:12px" data-s="marg"><input type="radio" name="stat" value="marg"> marginal</label>
      <label class="inline" style="font-size:12px" data-s="next" title="next-newline probabilities: the probability that the current line ends exactly h steps ahead, censored at the horizon. Its support is bounded, so the deepest stop holds the complete distribution."><input type="radio" name="stat" value="next" checked> next newline</label>
    </div></div>
  <div class="group"><label>forecast horizon D</label>
    <div class="inline"><input id="kslider" type="range" min="0" max="4" step="1" value="0">
    <span class="val" id="kval"></span></div></div>
  <div class="group"><label>color</label>
    <div class="inline"><select id="colorsel" title="Channels are occupancy-weighted averages over each cell's member states; P(newline next) equals the cell's own forecast (forecasts are linear in the mixture).">
      <option value="__chan__:chars remaining" selected>chars remaining (log)</option>
      <option value="__chan__:P(newline next)">P(newline next)</option>
      <option value="__chan__:c (chars into line)">c (chars into line)</option>
      <option value="__w__">w (true width)</option>
      <option value="__eric__">progress × width (eric)</option>
    </select></div></div>
  <div class="count" id="readout"></div>
</div>
<details class="more"><summary>filters</summary>
  <div id="filters"></div>
</details>
<div class="panelheads"><div>register view (c, w)</div><div>forecast embedding</div></div>
<div id="plot"></div>
<div class="foot">__FOOT__</div>
<script id="blog-payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const P = JSON.parse(document.getElementById("blog-payload").textContent);
// figure mode and URL state (2026-09-22): ?fig=1 strips the controls and
// restyles for a static capture; ?stat=, ?D=, ?color= pick the view; ?cam1=
// / ?cam2= fix the two cameras (JSON {"eye":{"x":..,"y":..,"z":..}})
const Q = new URLSearchParams(location.search);
const FIG = Q.get("fig") === "1";
const camOf = k => { try { return Q.get(k) ? JSON.parse(Q.get(k)) : null; } catch (e) { return null; } };
const CAM1 = camOf("cam1"), CAM2 = camOf("cam2");
const FIGFONT = '"STIXGeneral","STIX Two Text","Times New Roman",Times,serif';   // the paper's serif (Kyle 2026-09-23)
// figure mode: ?let=cd letters the two panels (c)/(d) so two captures can stack into one figure
const LET = /^[a-z]{2}$/.test(Q.get("let") || "") ? Q.get("let") : "ab";
// figure mode: ?arrows=r,w draws guiding arrows (Kyle 2026-09-25) — the "spine" of the cells
// along characters remaining (mean position of the cells at each r = w − c, pointing at r = 0)
// and along width (mean position at each w, pointing at the widest); a token may be limited to
// one panel with @reg or @emb, e.g. arrows=r,w@emb
const ARROWS = FIG ? (Q.get("arrows") || "").split(",").map(s => s.trim()).filter(Boolean) : [];
const wantArrow = (kind, side) => ARROWS.includes(kind) || ARROWS.includes(kind + "@" + side);
if (FIG) document.body.classList.add("fig");
function b64bytes(s){
  const bin = atob(s), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
}
function unpack16(p, n){
  const u = new Uint16Array(b64bytes(p.b).buffer.slice(0));
  const out = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
  for (let i = 0; i < n; i++)
    for (let d = 0; d < 3; d++)
      out[d][i] = p.lo[d] + u[i * 3 + d] * p.scale[d];
  return out;
}

const NC = P.cw.c.length;
const METRIC_OF = { marg: "marg_nl", next: "next_nl" };
// channels drawn on a log scale: the countdown spends most of its range
// far from the wrap, so a linear ramp hides the last few characters where
// the forecast actually moves. Values map through log(1 + x) (chars
// remaining reaches 0 in the doomed states, where no token fits) and the
// colorbar is ticked at round RAW values, so it still reads in characters.
const LOG_CHAN = new Set(["chars remaining"]);
function colorSpec(name, vals, suffix){
  const isLog = LOG_CHAN.has(name);
  const v = isLog ? vals.map(x => (x === null || !isFinite(x)) ? null
                                : Math.log1p(Math.max(x, 0)))
                  : vals;
  let lo = Infinity, hi = -Infinity;
  for (const x of v) {
    if (x === null || !isFinite(x)) continue;
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
  const cb = { title: { text: name + (isLog ? " (log scale)" : "") + suffix,
      side: "right", font: { size: 11 } },
    thickness: 12, len: 0.6, outlinewidth: 0, tickfont: { size: 10.5 } };
  if (isLog) {
    const tv = [], tt = [];
    for (const c of [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200]) {
      const q = Math.log1p(c);
      if (q >= lo - 1e-9 && q <= hi + 1e-9) { tv.push(q); tt.push(String(c)); }
    }
    if (tv.length >= 2) {
      cb.tickmode = "array"; cb.tickvals = tv; cb.ticktext = tt;
    }
  }
  return { v: v, cb: cb, cmin: lo, cmax: hi };
}
// opens (Kyle 2026-09-17) on the next-newline statistic at D = 8 (initUI
// seeks the nearest stop), colored by chars remaining
const F = { stat:"next", hmode:"k", ki:0,
            color:"__chan__:chars remaining" };
if (Q.get("stat") === "marg" || Q.get("stat") === "next") F.stat = Q.get("stat");
const COLOR_ALIAS = { rem: "__chan__:chars remaining", pnl: "__chan__:P(newline next)",
                      c: "__chan__:c (chars into line)", w: "__w__", eric: "__eric__" };
if (COLOR_ALIAS[Q.get("color")]) F.color = COLOR_ALIAS[Q.get("color")];
let SHOWN = [0, 0];                     // [drawn, total] under the filters

// display-only range filters over the member-mean cell channels
const FILTERS = [
  { key: "chars remaining", dec: 1 },
  { key: "c (chars into line)", dec: 0 },
  { key: "P(newline next)", dec: 2 },
];
const FR = {};
function updateFilterVals(){
  for (const f of FILTERS) {
    const r = FR[f.key];
    document.querySelector('[data-v="' + f.key + '"]').textContent =
      (r.lo <= r.min && r.hi >= r.max) ? "all"
        : r.lo.toFixed(f.dec) + " – " + r.hi.toFixed(f.dec);
  }
}
function passes(chanSrc, i){
  for (const f of FILTERS) {
    const r = FR[f.key];
    if (r.lo <= r.min && r.hi >= r.max) continue;
    const v = chanSrc[f.key][i];
    if (v < r.lo - 1e-9 || v > r.hi + 1e-9) return false;
  }
  return true;
}
(function buildFilters(){
  const host = document.getElementById("filters");
  for (const f of FILTERS) {
    let mn = Infinity, mx = -Infinity;
    for (const v of P.cw.chan[f.key]) { if (v < mn) mn = v; if (v > mx) mx = v; }
    FR[f.key] = { min: mn, max: mx, lo: mn, hi: mx };
    const g = document.createElement("div");
    g.className = "group frow";
    g.innerHTML = "<label>" + f.key + "</label>" +
      '<div class="inline"><span class="dual"><span class="track"></span>' +
      '<span class="sel" data-s="' + f.key + '"></span>' +
      '<input type="range" min="0" max="100" value="0" data-k="' + f.key +
      '" data-e="lo"><input type="range" min="0" max="100" value="100" ' +
      'data-k="' + f.key + '" data-e="hi"></span> ' +
      '<span class="val" data-v="' + f.key + '">all</span></div>';
    host.appendChild(g);
  }
  const g = document.createElement("div");
  g.className = "group";
  g.innerHTML = "<label>&nbsp;</label>";
  const rb = document.createElement("button");
  rb.className = "ghost"; rb.textContent = "reset filters";
  rb.addEventListener("click", () => {
    for (const f of FILTERS) {
      FR[f.key].lo = FR[f.key].min; FR[f.key].hi = FR[f.key].max;
      syncDual(f.key);
    }
    updateFilterVals(); render();
  });
  g.appendChild(rb); host.appendChild(g);
  host.addEventListener("input", e => {
    const k = e.target.dataset.k; if (!k) return;
    const r = FR[k];
    const v = r.min + (r.max - r.min) * (+e.target.value) / 100;
    if (e.target.dataset.e === "lo") r.lo = Math.min(v, r.hi);
    else r.hi = Math.max(v, r.lo);
    syncDual(k); updateFilterVals(); render();
  });
  function pctOf(r, v){
    return (v - r.min) / Math.max(r.max - r.min, 1e-9) * 100;
  }
  function syncDual(k){
    const r = FR[k];
    const lo = host.querySelector('input[data-e="lo"][data-k="' + k + '"]');
    const hi = host.querySelector('input[data-e="hi"][data-k="' + k + '"]');
    const sel = host.querySelector('[data-s="' + k + '"]');
    const a = pctOf(r, r.lo), b = pctOf(r, r.hi);
    lo.value = a; hi.value = b;
    sel.style.left = a + "%";
    sel.style.width = Math.max(b - a, 0) + "%";
    lo.style.zIndex = (a + b) / 2 > 55 ? 5 : 3;
    hi.style.zIndex = 4;
  }
  for (const f of FILTERS) syncDual(f.key);
  updateFilterVals();
})();

function metric(){ return METRIC_OF[F.stat]; }
function stops(){ return P.ks[metric()]; }
function curStop(){ const s = stops();
  return s[Math.min(F.ki, s.length - 1)]; }

// decode caches
const embCache = new Map();
function embAt(m, mode, idx){
  const key = m + "|" + mode + "|" + idx;
  if (!embCache.has(key)) {
    const pk = mode === "k" ? P.cw.emb[m][idx] : P.cw.gemb[m][idx];
    embCache.set(key, unpack16(pk, NC));
  }
  return embCache.get(key);
}
function currentEmb(){
  const m = metric();
  if (F.hmode === "g") return embAt(m, "g", F.ki);
  return embAt(m, "k", P.ks[m].indexOf(curStop()));
}

// Eric's 2-D progress × width map: the shared eric_color.js (injected at
// build time by widget_common.eric_color_js), so the colors match the
// activation widgets exactly; progress = c / w, width scaled over THIS
// edition's range.
__ERIC_COLOR_JS__
let ERIC = null;
function colorsFor(){
  if (F.color === "__eric__") {
    if (!ERIC) ERIC = Array.from({ length: NC }, (_, i) =>
      ericColor(P.cw.c[i] / P.cw.w[i], P.cw.w[i], P.config.w0, P.config.w1));
    return { eric: true, arr: ERIC, name: "progress × width" };
  }
  if (F.color === "__w__")
    return { arr: P.cw.w, name: "w (true width)", suffix: "" };
  const name = F.color.slice(9);
  return { arr: P.cw.chan[name], name: name, suffix: " (member mean)" };
}

function nullJoin(){          // per-width polylines in ONE trace via nulls
  const x = [], y = [], z = [], c = [], cd = [];
  return { x: x, y: y, z: z, c: c, cd: cd,
    push(px, py, pz, pc, pcd){
      x.push(px); y.push(py); z.push(pz); c.push(pc); cd.push(pcd); },
    gap(){ x.push(null); y.push(null); z.push(null); c.push(null);
      cd.push([null, null]); } };
}

function traces(){
  const emb = currentEmb();
  const col = colorsFor();
  const left = nullJoin(), right = nullJoin();
  let lastW = null, broke = false, nShown = 0;
  for (let b = 0; b < NC; b++) {
    if (!passes(P.cw.chan, b)) { broke = true; continue; }
    if (lastW !== null && (P.cw.w[b] !== lastW || broke)) {
      left.gap(); right.gap();
    }
    broke = false; lastW = P.cw.w[b]; nShown++;
    const pcd = [P.cw.c[b], P.cw.w[b]];
    left.push(P.cw.c[b], P.cw.w[b], 0, col.arr[b], pcd);
    right.push(emb[0][b], emb[1][b], emb[2][b], col.arr[b], pcd);
  }
  SHOWN = [nShown, NC];
  const hover = "c %{customdata[0]} · w %{customdata[1]}<extra></extra>";
  const cs = col.eric ? null : colorSpec(col.name, left.c, col.suffix);
  const out = [];
  for (const [side, seg] of [["scene", left], ["scene2", right]]) {
    const m = col.eric
      ? { size: FIG ? 6.5 : 3.0, color: seg.c.map(x => x === null ? "rgba(0,0,0,0)" : x) }
      : { size: FIG ? 6.5 : 3.0, color: cs.v, colorscale: "Viridis",
          cmin: cs.cmin, cmax: cs.cmax };
    if (side === "scene2" && !col.eric) {
      m.showscale = true;
      // figure mode: a sparser log ladder on the colorbar (Kyle 2026-09-23), bigger type
      const sparse = (FIG && cs.cb.tickmode === "array") ? (() => {
        const tv = [], tt = [];
        for (const c of [0, 2, 5, 15, 30, 60, 120]) {
          const q = Math.log1p(c);
          if (q >= cs.cmin - 1e-9 && q <= cs.cmax + 1e-9) { tv.push(q); tt.push(String(c)); }
        }
        return { tickvals: tv, ticktext: tt };
      })() : {};
      m.colorbar = FIG ? Object.assign({}, cs.cb, sparse, { thickness: 22, len: 0.55, outlinewidth: 0,
          title: { text: "<b>" + cs.cb.title.text.replace(" (member mean)", "").replace(" (log scale)", " (log)") + "</b>",
                   side: "right", font: { size: 24 } },
          tickfont: { size: 19 } }) : cs.cb;
    }
    out.push({ type: "scatter3d", mode: "markers", scene: side,
      x: seg.x, y: seg.y, z: seg.z, marker: m,
      customdata: seg.cd, hovertemplate: hover,
      showlegend: false });
  }
  return out;
}

// ---- guiding arrows (figure mode) --------------------------------------------------------
// The spine of the cell cloud along a variable: the mean position of the cells sharing each
// value, in the register plane (c, w, 0) and in the current embedding, ordered so the arrow
// points the way the variable "runs": chars remaining towards r = 0, width from the
// narrowest to the widest documents. The arrows themselves are drawn in the picture plane
// (Kyle 2026-09-25, "more elegant"): the spine is projected through invisible scene
// annotations, whose on-screen positions Plotly hands back, and the arrow is then a thin
// paper-referenced stroke set a fixed distance beside the dots, with a filled head and the
// symbol r or w next to it.
const W_SPINE_R = 8;      // the width spine runs across the ends of the per-width traces (r <= this)
// the chars-remaining spine averages the cells of widths in [R_SPINE_W[0], R_SPINE_W[1]]
// (?rw=lo or ?rw=lo-hi; default all widths) and starts at r = R_SPINE_MAX (?rmax=; default 2D,
// far enough back that it rounds the coil of long-remaining cells). It is drawn solid from
// r = R_SOLID (?rsolid=; default D - 8, where the cloud fans out) to the line end, and fades
// in over the stretch before that: the coil is where the path only roughly continues.
const R_SPINE_W = (() => { const m = (Q.get("rw") || "").match(/^(\d+)(?:-(\d+))?$/);
  return m ? [+m[1], m[2] ? +m[2] : Infinity] : [0, Infinity]; })();
const R_SPINE_MAX = +Q.get("rmax") || null;
const R_SOLID = +Q.get("rsolid") || null;
function spineData(){
  const emb = currentEmb();
  const rmax = R_SPINE_MAX || (F.hmode === "g" ? Infinity : 2 * curStop());
  const groups = { r: new Map(), w: new Map() };
  const cen = [0, 0, 0]; let ncen = 0;
  for (let b = 0; b < NC; b++) {
    if (!passes(P.cw.chan, b)) continue;
    const c = P.cw.c[b], w = P.cw.w[b];
    cen[0] += emb[0][b]; cen[1] += emb[1][b]; cen[2] += emb[2][b]; ncen++;
    for (const [kind, key] of [["r", w - c], ["w", w]]) {
      if (kind === "w" && w - c > W_SPINE_R) continue;   // near the line end, where the traces separate
      if (kind === "r" && (w < R_SPINE_W[0] || w > R_SPINE_W[1] || w - c > rmax)) continue;
      let g = groups[kind].get(key);
      if (!g) { g = { n: 0, reg: [0, 0], emb: [0, 0, 0] }; groups[kind].set(key, g); }
      g.n++; g.reg[0] += c; g.reg[1] += w;
      g.emb[0] += emb[0][b]; g.emb[1] += emb[1][b]; g.emb[2] += emb[2][b];
    }
  }
  const out = {};
  // a mean over very few cells (the largest r: only the widest documents early in a line) is
  // noisy and would put a hook on the arrow's tail, so such groups are dropped
  const NMIN = { r: R_SPINE_W[1] < Infinity ? 1 : 10, w: 3 };   // a width band is thin by design
  for (const kind of ["r", "w"]) {
    const keys = [...groups[kind].keys()].filter(k => groups[kind].get(k).n >= NMIN[kind])
      .sort((a, b) => kind === "r" ? b - a : a - b);
    const reg = [], em = [];
    for (const k of keys) {
      const g = groups[kind].get(k);
      reg.push([g.reg[0] / g.n, g.reg[1] / g.n, 0]);
      em.push([g.emb[0] / g.n, g.emb[1] / g.n, g.emb[2] / g.n]);
    }
    const sm = smooth(em, 3), kept = thinIdx(sm, 0.01);
    out[kind] = { reg: reg, regKeys: keys, emb: kept.map(i => sm[i]), embKeys: kept.map(i => keys[i]) };
  }
  out.center = ncen ? cen.map(v => v / ncen) : [0, 0, 0];   // the cloud's centroid: arrows sit on its far side
  return out;
}
function smooth(pts, half){            // moving average along the polyline
  return pts.map((_, i) => {
    const lo = Math.max(0, i - half), hi = Math.min(pts.length - 1, i + half);
    const s = pts[0].map(() => 0); let n = 0;
    for (let j = lo; j <= hi; j++) { pts[j].forEach((v, a) => { s[a] += v; }); n++; }
    return s.map(v => v / n);
  });
}
function thinIdx(pts, frac){             // indices kept when dropping points within frac * span of the last kept one
  if (pts.length < 2) return pts.map((_, i) => i);
  let span = 0;
  for (let a = 0; a < 3; a++) { const v = pts.map(p => p[a]); span = Math.max(span, Math.max(...v) - Math.min(...v)); }
  const eps = frac * (span || 1), out = [0];
  for (let i = 1; i < pts.length; i++) {
    const q = pts[out[out.length - 1]], p = pts[i];
    if (Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) >= eps) out.push(i);
  }
  return out;
}
// style knobs (figure mode; Kyle 2026-09-25, second pass):
//   aw=<ink px>,<halo px>      stroke widths (4.5, 9)
//   aink=<hex>                 ink colour (5a5a5a: a mid grey, so the guides sit behind the data)
//   aop=<0..1>                 ink opacity (1)
//   aoff=26 | r:26,w:44        sideways offset beside the dots, px
//   alab=tip|tail|join|<fraction>   where the symbol sits, both arrows or r:join,w:tail; join is
//                              where r turns solid; a fraction is measured along the arrow from its tail
//   wend=<fraction>            stop the width arrow at that fraction of its length (1: the widest)
//   atop=r|w                   which arrow is drawn on top where the two cross (w); its white
//                              halo cuts the other's stroke, an over/under crossing
//   atail=fade|dash|none       how the r arrow's stretch before r = rsolid is drawn (fade);
//                              atailf=<fraction> overrides that stretch as a fraction of the length
//   adebug=1                   also draw the raw projected spines, thin red
const ARROW_INK = /^[0-9a-fA-F]{6}$/.test(Q.get("aink") || "") ? "#" + Q.get("aink") : "#5a5a5a";
const AOP = Math.min(1, Math.max(0.05, +Q.get("aop") || 1));
const AW = (() => { const m = (Q.get("aw") || "").match(/^(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)$/);
  return m ? [+m[1], +m[2]] : [4.5, 9]; })();
const perArrow = (name, dflt, re) => { const v = Object.assign({}, dflt);
  for (const tok of (Q.get(name) || "").split(",")) {
    const m = tok.match(re);
    if (m) { if (m[1]) v[m[1]] = m[2]; else v.r = v.w = m[2]; }
  }
  return v; };
const AOFF = perArrow("aoff", { r: 26, w: 44 }, /^(?:([rw]):)?(\d+(?:\.\d+)?)$/);
const ALAB = perArrow("alab", { r: "join", w: "tail" }, /^(?:([rw]):)?(tip|tail|join|0?\.\d+|1)$/);
const WEND = Math.min(1, Math.max(0.2, +Q.get("wend") || 1));
const ATOP = Q.get("atop") === "r" ? "r" : "w";
const ATAIL = ["fade", "dash", "none"].includes(Q.get("atail")) ? Q.get("atail") : "fade";
const ATAILF = +Q.get("atailf") ? Math.min(0.9, Math.max(0.05, +Q.get("atailf"))) : null;
const ADEBUG = Q.get("adebug") === "1";
const OVERLAY = { probes: { scene: [], scene2: [] }, arrows: [] };   // planArrows() -> drawArrowOverlays()
const probe = p => ({ x: p[0], y: p[1], z: p[2], text: "·", showarrow: false, opacity: 0,
                      font: { size: 4 }, captureevents: false });
function planArrows(){
  OVERLAY.probes = { scene: [], scene2: [] }; OVERLAY.arrows = [];
  const SP = spineData();
  const regCenter = [P.config.w1 / 2, (P.config.w0 + P.config.w1) / 2, 0];
  const add = (side, kind, pts, center, keys) => {
    if (pts.length < 2) return;
    const pr = OVERLAY.probes[side], idx = pts.map(p => (pr.push(probe(p)), pr.length - 1));
    pr.push(probe(center));
    OVERLAY.arrows.push({ side: side, kind: kind, idx: idx, cidx: pr.length - 1, keys: keys });
  };
  if (wantArrow("r", "reg")) add("scene",  "r", SP.r.reg, regCenter, SP.r.regKeys);
  if (wantArrow("w", "reg")) add("scene",  "w", SP.w.reg, regCenter, SP.w.regKeys);
  if (wantArrow("r", "emb")) add("scene2", "r", SP.r.emb, SP.center, SP.r.embKeys);
  if (wantArrow("w", "emb")) add("scene2", "w", SP.w.emb, SP.center, SP.w.embKeys);
}
// 2-D polyline helpers (screen px)
const seglen = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);
function cumlen(P){ const L = [0]; for (let i = 1; i < P.length; i++) L.push(L[i - 1] + seglen(P[i - 1], P[i])); return L; }
function cutAt(P2, frac){                 // the first part of a polyline, by fraction of its length
  const L = cumlen(P2), target = frac * L[L.length - 1], out = [P2[0]];
  for (let i = 1; i < P2.length; i++) {
    if (L[i] <= target) { out.push(P2[i]); continue; }
    const t = (target - L[i - 1]) / ((L[i] - L[i - 1]) || 1);
    out.push([P2[i - 1][0] + t * (P2[i][0] - P2[i - 1][0]), P2[i - 1][1] + t * (P2[i][1] - P2[i - 1][1])]);
    break;
  }
  return out.length >= 2 ? out : P2.slice(0, 2);
}
function resample(P, step){               // points every `step` px along the polyline
  const L = cumlen(P), total = L[L.length - 1], out = [];
  if (total <= 0) return P.slice();
  let j = 1;
  for (let s = 0; s < total; s += step) {
    while (j < P.length - 1 && L[j] < s) j++;
    const t = (s - L[j - 1]) / ((L[j] - L[j - 1]) || 1);
    out.push([P[j - 1][0] + t * (P[j][0] - P[j - 1][0]), P[j - 1][1] + t * (P[j][1] - P[j - 1][1])]);
  }
  out.push(P[P.length - 1]);
  return out;
}
function smoothSym(P, h){                 // moving average whose window shrinks at the ends: ends stay put
  return P.map((_, i) => {
    const k = Math.min(h, i, P.length - 1 - i); let x = 0, y = 0;
    for (let j = i - k; j <= i + k; j++) { x += P[j][0]; y += P[j][1]; }
    return [x / (2 * k + 1), y / (2 * k + 1)];
  });
}
function outward(P, i, C, k){             // unit normal at P[i], on the side away from C
  const a = P[Math.max(0, i - k)], b = P[Math.min(P.length - 1, i + k)];
  let nx = -(b[1] - a[1]), ny = b[0] - a[0]; const nn = Math.hypot(nx, ny) || 1; nx /= nn; ny /= nn;
  if (nx * (P[i][0] - C[0]) + ny * (P[i][1] - C[1]) < 0) { nx = -nx; ny = -ny; }
  return [nx, ny];
}
// read the probes' screen positions (CSS px, relative to the plot div) per scene
function probePositions(gd, side){
  const gr = gd.getBoundingClientRect(), out = [];
  gd.querySelectorAll("g.annotation-" + side).forEach(g => {
    const t = g.querySelector("text"); if (!t) return;
    const r = t.getBoundingClientRect();
    out[+g.getAttribute("data-index")] = [r.left + r.width / 2 - gr.left, r.top + r.height / 2 - gr.top];
  });
  return out;
}
function drawArrowOverlays(){
  const gd = document.getElementById("plot"), gs = gd._fullLayout._size;
  const toPaper = p => [(p[0] - gs.l) / gs.w, 1 - (p[1] - gs.t) / gs.h];
  const pathOf = (pts, close) => "M" + pts.map(p => toPaper(p).map(v => v.toFixed(5)).join(",")).join("L") + (close ? "Z" : "");
  const sh = (pth, col, wid, op, fill, dash) => ({ type: "path", path: pth, xref: "paper", yref: "paper", layer: "above",
    line: Object.assign({ color: col, width: wid }, dash ? { dash: dash } : {}), fillcolor: fill || "rgba(0,0,0,0)", opacity: op });
  const pos = { scene: probePositions(gd, "scene"), scene2: probePositions(gd, "scene2") };
  const layers = {}, anns = [], debug = [];
  for (const A of OVERLAY.arrows) {
    const okI = A.idx.map((i, j) => pos[A.side][i] ? j : -1).filter(j => j >= 0);
    let P2 = okI.map(j => pos[A.side][A.idx[j]]); const keys = okI.map(j => A.keys[j]);
    const C = pos[A.side][A.cidx];
    if (P2.length < 2 || !C) continue;
    if (ADEBUG) debug.push(sh(pathOf(P2), "#d62728", 1.5, 1));
    if (A.kind === "w" && WEND < 1) P2 = cutAt(P2, WEND);
    // where r turns solid, as a fraction of the raw path's length
    let solidFrac = 0;
    if (A.kind === "r") {
      if (ATAILF) solidFrac = ATAILF;
      else {
        const rs = R_SOLID || (F.hmode === "g" ? 0 : curStop() - 8), LR = cumlen(P2);
        const js = keys.findIndex(k => k <= rs);
        solidFrac = js > 0 ? LR[js] / LR[LR.length - 1] : 0;
      }
    }
    // even spacing, smooth, step aside along the outward normal, smooth again
    let S = smoothSym(resample(P2, 4), 5);
    const off = +AOFF[A.kind];
    S = S.map((p, i) => { const n = outward(S, i, C, 4); return [p[0] + off * n[0], p[1] + off * n[1]]; });
    S = smoothSym(S, 4);
    const L = cumlen(S), total = L[L.length - 1];
    // head: a filled triangle whose tip sits a little past the spine's end
    const e = S[S.length - 1], f = S[Math.max(0, S.length - 4)];
    let dx = e[0] - f[0], dy = e[1] - f[1]; const dn = Math.hypot(dx, dy) || 1; dx /= dn; dy /= dn;
    const HL = 15, HW = 5.5, tip = [e[0] + 0.5 * HL * dx, e[1] + 0.5 * HL * dy];
    const base = [tip[0] - HL * dx, tip[1] - HL * dy];
    const hl = [base[0] - HW * dy, base[1] + HW * dx], hr = [base[0] + HW * dy, base[1] - HW * dx];
    const shaft = S.filter((_, i) => L[i] < total - 0.5 * HL).concat([[base[0] + 2 * dx, base[1] + 2 * dy]]);
    // the shaft in pieces: a tail (r only) that fades in or is dotted, then the solid rest
    const pieces = [];
    const SL = cumlen(shaft), ST = SL[SL.length - 1];
    const tailEnd = A.kind === "r" && ATAIL !== "none" ? solidFrac * ST : 0;
    // pieces by index, each sharing its boundary point with the next, so the stroke has no seams
    const idxAt = d => { let i = 0; while (i < SL.length - 1 && SL[i + 1] <= d) i++; return i; };
    const slice = (lo, hi) => shaft.slice(idxAt(lo), Math.min(shaft.length, idxAt(hi) + 2));
    if (ATAIL === "fade" && tailEnd > 8) {
      const K = 12;
      for (let j = 0; j < K; j++) {
        const seg = slice(j * tailEnd / K, (j + 1) * tailEnd / K); if (seg.length < 2) continue;
        pieces.push({ pts: seg, op: 0.06 + 0.94 * Math.pow((j + 0.5) / K, 1.3) });
      }
    } else if (ATAIL === "dash" && tailEnd > 8) {
      pieces.push({ pts: slice(0, tailEnd), op: 1, dash: "2px,5px" });
    }
    pieces.push({ pts: slice(tailEnd, ST), op: 1 });
    const out = [];
    // the halo fades faster than the ink, so a faint tail does not carve a white track through the dots
    for (const pc of pieces) if (pc.pts.length >= 2 && AW[1] > AW[0]) out.push(sh(pathOf(pc.pts), "#ffffff", AW[1], 0.9 * pc.op * pc.op, null, pc.dash));
    if (AW[1] > AW[0]) out.push(sh(pathOf([tip, hl, hr], true), "#ffffff", AW[1] - AW[0] + 1, 0.9, "#ffffff"));
    for (const pc of pieces) if (pc.pts.length >= 2) out.push(sh(pathOf(pc.pts), ARROW_INK, AW[0], AOP * pc.op, null, pc.dash));
    out.push(sh(pathOf([tip, hl, hr], true), ARROW_INK, 1, AOP, ARROW_INK));
    layers[A.kind] = (layers[A.kind] || []).concat(out);
    // the symbol, a little further out than the stroke
    const at = ALAB[A.kind]; let Lp;
    if (at === "tip") Lp = [tip[0] + 16 * dx, tip[1] + 16 * dy];
    else if (at === "tail") { const s0 = S[0], s1 = S[Math.min(S.length - 1, 4)]; let tx = s0[0] - s1[0], ty = s0[1] - s1[1];
      const tn = Math.hypot(tx, ty) || 1; Lp = [s0[0] + 16 * tx / tn, s0[1] + 16 * ty / tn]; }
    else { const target = (at === "join" ? (solidFrac || 0.3) : +at) * total; let i = 0; while (i < S.length - 1 && L[i] < target) i++;
      const n = outward(S, i, C, 4); Lp = [S[i][0] + 20 * n[0], S[i][1] + 20 * n[1]]; }
    const lp = toPaper(Lp);
    anns.push({ x: lp[0], y: lp[1], xref: "paper", yref: "paper", showarrow: false,
      text: "<b><i>" + A.kind + "</i></b>", xanchor: "center", yanchor: "middle",
      font: { size: 26, color: ARROW_INK, family: FIGFONT }, bgcolor: "rgba(255,255,255,0.6)", borderpad: 1 });
  }
  // draw order: the arrow named by atop goes last, so its halo cuts the other where they cross
  const order = ATOP === "r" ? ["w", "r"] : ["r", "w"];
  const shapes = [].concat(...order.map(k => layers[k] || []), debug);
  Plotly.relayout(gd, { shapes: shapes, annotations: anns, "scene.annotations": [], "scene2.annotations": [] });
}

const AXIS = t => FIG
  ? { title: { text: t ? "<b>" + t + "</b>" : "", font: { size: 26, color: "#1a1a1a" } },
      tickfont: { size: 17, color: "#444" }, gridcolor: "#e3e3e3",
      zeroline: false, showbackground: false, linecolor: "#8a8a8a", nticks: 4,
      showspikes: false }
  : { title: { text: t, font: { size: 11 } },
      tickfont: { size: 10, color: "#6b6b6b" }, gridcolor: "#e8e6e1",
      zeroline: false, showbackground: true, backgroundcolor: "#faf8f4",
      showspikes: false };
const EAXIS = t => FIG ? Object.assign(AXIS(t), { showticklabels: false, ticks: "" }) : AXIS(t);
let first = true;
function render(){
  const layout = { margin: { l: 0, r: 0, t: 4, b: 0 }, showlegend: false,
    paper_bgcolor: "rgba(0,0,0,0)", hovermode: "closest",
    uirevision: "keep",
    hoverlabel: { font: { size: 11.5, color: "#fff" }, bgcolor: "#1a1a1a",
      bordercolor: "#1a1a1a" },
    scene: Object.assign({ domain: { x: [0, 0.5] }, aspectmode: "data", uirevision: "keep" },
      // figure mode pins the register plane's aspect: Plotly's data mode normalises the three
      // ranges by their geometric mean, so anything lifted off the flat plane (the guiding
      // arrows) would shrink the whole panel; these ratios reproduce the flat plane's look
      FIG ? (() => { const rx = P.config.w1, ry = P.config.w1 - P.config.w0, gm = Math.cbrt(rx * ry * 2);
                     return { aspectmode: "manual", aspectratio: { x: rx / gm, y: ry / gm, z: 0.3 } }; })() : {},
      { xaxis: AXIS(FIG ? "c" : "c (chars into line)"),
      yaxis: AXIS(FIG ? "w" : "w (true width)"),
      // the register view is a flat plane: figure mode blanks its degenerate vertical axis
      zaxis: FIG ? Object.assign(AXIS(""), { showticklabels: false, showgrid: false, ticks: "" }) : AXIS(""),
      // figure mode pulls the register view back so the whole (c, w) plane fits
      // (the full-scale editions' plane is ~150 x 130, so they sit further back still)
      camera: CAM1 || (FIG ? (P.preset === "small" ? { eye: { x: 3.0, y: -4.1, z: 3.0 } }
                                                   : { eye: { x: 5.2, y: -7.0, z: 5.2 } })
                           : { eye: { x: 1.4, y: -1.6, z: 0.9 } }) }),
    scene2: { domain: { x: [0.5, 1] }, aspectmode: "data", uirevision: "keep",
      // embedding coordinates are PC scores, so figure mode keeps the axis names and drops the numbers
      xaxis: EAXIS("emb 1"), yaxis: EAXIS("emb 2"), zaxis: EAXIS("emb 3"),
      // figure mode (Kyle 2026-09-22): the view turned about emb 3 so chars remaining runs left to right
      camera: CAM2 || (FIG ? { eye: { x: 1.12, y: -1.72, z: 0.9 } } : { eye: { x: 1.5, y: 1.4, z: 0.9 } }) } };
  if (FIG) layout.font = { family: FIGFONT };
  if (FIG) {                                   // captions name the view
    const heads = document.querySelectorAll(".panelheads div");
    // the draft's names: the "statistic" control picks the vector; the picture is the
    // next-newline embedding or the marginal forecast embedding
    const st = curStop(), emb = F.stat === "next" ? "Next-newline embedding" : "Marginal forecast embedding";
    heads[0].innerHTML = '<span class="lt">(' + LET[0] + ')</span><b>Register view</b> (c, w)';
    heads[1].innerHTML = '<span class="lt">(' + LET[1] + ')</span><b>' + emb + '</b> · D = <b>' + st + '</b>';
  }
  const tr = traces();
  if (ARROWS.length) {                         // guiding arrows: probes first, overlays once drawn
    planArrows();
    layout.scene.annotations = OVERLAY.probes.scene; layout.scene2.annotations = OVERLAY.probes.scene2;
  }
  const drawn = (first ? Plotly.newPlot : Plotly.react)("plot", tr, layout,
    { displayModeBar: false, responsive: true });
  if (ARROWS.length) drawn.then(() => setTimeout(drawArrowOverlays, 60));
  first = false;
  const kv = document.getElementById("kval");
  if (F.hmode === "g") {
    const g = P.gammas[F.ki];
    kv.textContent = "≈" + Math.round(1 / (1 - g)) + " steps (γ = " + g + ")";
  } else {
    const st = curStop(), sl = stops();
    kv.textContent = "D = " + st +
      (F.stat === "next" && st === sl[sl.length - 1] ? " (complete)" : "");
  }
  let ro = "<b>" + NC.toLocaleString() + "</b> (c, w) cells · " +
    (P.config.w1 - P.config.w0 + 1) + " widths · pooled from " +
    P.N.toLocaleString() + " belief states";
  if (SHOWN[0] < SHOWN[1])
    ro += " · <b>showing " + SHOWN[0].toLocaleString() + "/" +
      SHOWN[1].toLocaleString() + "</b> (filtered)";
  document.getElementById("readout").innerHTML = ro;
}

// effective horizon: hard mode reads the stop; discounted mode reads
// the mean lookahead 1/(1-gamma) (gamma = 0 is one step). Switching
// statistic or horizon mode keeps the nearest available horizon
// instead of jumping to the deepest stop.
function effHorizon(){
  if (F.hmode === "g") {
    const g = P.gammas[F.ki];
    return g <= 0 ? 1 : 1 / (1 - g);
  }
  return curStop();
}
function seekKi(h){
  const opts = F.hmode === "g"
    ? P.gammas.map(g => (g <= 0 ? 1 : 1 / (1 - g)))
    : stops();
  let best = 0, bd = Infinity;
  for (let i = 0; i < opts.length; i++) {
    const d = Math.abs(opts[i] - h);
    if (d < bd) { bd = d; best = i; }
  }
  F.ki = best;
  syncSlider();
}
function syncSlider(){
  const n = (F.hmode === "g" ? P.gammas.length : stops().length);
  const sl = document.getElementById("kslider");
  sl.max = n - 1;
  if (F.ki > n - 1) F.ki = n - 1;
  sl.value = F.ki;
}
function setDefaultKi(){
  F.ki = (F.hmode === "g" ? P.gammas.length : stops().length) - 1;
  syncSlider();
}
document.querySelectorAll("input[name=stat]").forEach(r =>
  r.addEventListener("change", e => { const h = effHorizon();
    F.stat = e.target.value; seekKi(h); render(); }));
document.querySelectorAll("input[name=hmode]").forEach(r =>
  r.addEventListener("change", e => { const h = effHorizon();
    F.hmode = e.target.value; seekKi(h); render(); }));
document.getElementById("kslider").addEventListener("input", e => {
  F.ki = +e.target.value; render(); });
document.getElementById("colorsel").addEventListener("change", e => {
  F.color = e.target.value; render(); });
// preset-driven UI: hide statistics with no data
(function initUI(){
  const have = new Set(P.metrics);
  document.querySelectorAll("#statgroup [data-s]").forEach(el => {
    if (!have.has(METRIC_OF[el.dataset.s])) el.style.display = "none"; });
  if (!have.has(METRIC_OF[F.stat])) {          // an edition without next_nl
    F.stat = "marg";
  }
  document.querySelector('input[name=stat][value="' + F.stat + '"]').checked = true;
  document.getElementById("colorsel").value = F.color;
  const D0 = parseInt(Q.get("D"), 10);
  if (Number.isFinite(D0)) seekKi(D0);         // ?D= picks the nearest stop
  else seekKi(8);                              // opens at D = 8 (nearest stop)
})();
render();
</script>
</body>
</html>
"""

foot = (
    f"Cells: one per (position c, true width w) — the exact time-average "
    f"of the belief states a width-w document occupies at c chars into a "
    f"line, over 512-token documents with the first line skipped "
    f"({NC:,} cells pooled from {NK:,} reachable post-first-newline "
    "states; markers only). Cell channels and colors are "
    "occupancy-weighted member means: for forecast quantities such as "
    "P(newline next) this equals the cell's own forecast, since "
    "forecasts are linear in the mixture. "
    "Right panel: occupancy-weighted PCA(3) fitted on the cells' exact "
    "newline-forecast features (per-step newline probabilities"
    + ("; exact length-k newline-placement probabilities for the joint "
       "view" if "joint_nl" in KS else "")
    + "; the censored next-newline probabilities for the next-newline view). "
    "State-level tie censuses are computed as build anchors and "
    "their class stats ship for the validator; no per-state data ships. "
    "Embeddings are procrustes-aligned across the slider and across "
    "the statistic and observable views (one shared frame), so the "
    "controls morph the picture rather than re-orient it"
    + ("; discounted mode weights depth h by (1−γ)γ^(h−1) "
       "with exact tail completion; γ = 0 evaluates to the first stop "
       f"exactly, and the grid ends at γ = {GAMMAS[-1]} "
       f"(≈{round(1 / (1 - GAMMAS[-1]))}-step lookahead) — the deepest "
       "hard horizons live on the hard-D slider under their own names"
       if GAMMAS else "; the slider is the hard horizon D")
    + ". Config: token lengths "
    f"{list(CFG.tok)}, widths {CFG.w0}–{CFG.w1}, uniform prior. "
    f"Built by make_blog_explorer.py {PRESET}; validated by "
    f"validate_blog_explorer.mjs {PRESET}.")

from widget_common import eric_color_js  # noqa: E402  (shared colormap JS, eric_color.js)
html = (HTML
        .replace("__ERIC_COLOR_JS__", eric_color_js())
        .replace("__TITLE__", "Register distance and forecast distance — "
                 + ("the belief manifold, embedded two ways"
                    if PRESET == "small" else "the full-scale mixture"))
        .replace("__H1__", "Register distance and forecast distance")
        .replace("__CFGLABEL__",
                 f"token lengths {'–'.join(str(c) for c in (CFG.tok[0], CFG.tok[-1]))} · "
                 f"widths {CFG.w0}–{CFG.w1} · uniform prior")
        .replace("__SUB__", SUB_SMALL if PRESET == "small" else SUB_BIG)
        .replace("__FOOT__", foot)
        .replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))
out_path = os.path.join(HERE, "data", OUT if SKIP_LINES == 1 else OUT.replace(".html", f"_skip{SKIP_LINES}.html"))
with open(out_path, "w") as f:
    f.write(html)
print(f"wrote {os.path.basename(out_path)} ({os.path.getsize(out_path)/1e6:.1f} MB)")
