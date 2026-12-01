# Core library: the line-wrap minimal sufficient statistic (MSS) as a native
# generator, its prediction-space gauges, and (c, w) centroid machinery.
#
# The MSS (the post's appendix on the predictive-generator analysis) is s = (t, L, U, mode):
# a character counter t, a width-interval [L, U] on which the posterior is the
# prior restricted (a staircase-weighted interval in pending mode), and a
# normal/pending flag. Its update is unifilar (deterministic per symbol) and its
# emission law is the exact Bayes predictive, so
#
#     T[x, s, s'] = P(x | s) * 1[s' = update(s, x)]
#
# is a nonnegative row-stochastic generator on the BFS-reachable causal states —
# the epsilon-machine of the nonergodic width mixture. Every prediction-space
# embedding here is a linear read off that generator:
#
#     card[s, h, x]   = P(X_{h+1} = x | s)          (forecast card, horizon H)
#     hazard[s, h]    = card[s, h, NL]              (newline schedule = hazard gauge)
#     fpass[s, h]     = P(first NL at step h+1 | s) (first-passage / survival gauge)
#
# No Hankel machinery is needed: the MSS is already a minimal *presentation*, and
# the gauges are direct matrix reads, not rank factorizations. (Hankel re-enters
# only if you want canonical linear-algebraic coordinates of the *process* or
# minimal GHMMs — neither is required to embed the statistic by what it predicts.)
#
# Conventions match matrices.py / the docs: row states, T[x, from, to],
# belief updates eta -> eta T_x. Newline is the LAST symbol.
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MssConfig:
    w0: int = 10                        # smallest candidate width
    w1: int = 30                        # largest candidate width
    tok: tuple = (1, 2, 3)              # token lengths in characters
    p: tuple = None                     # token selection probs (default uniform)
    prior: tuple = None                 # width prior over w0..w1 (default uniform)

    def __post_init__(self):
        n = len(self.tok)
        if self.p is None:
            object.__setattr__(self, "p", tuple(1.0 / n for _ in range(n)))
        if self.prior is None:
            nw = self.w1 - self.w0 + 1
            object.__setattr__(self, "prior", tuple(1.0 / nw for _ in range(nw)))
        assert self.w0 >= max(self.tok), "need w0 >= max token (token must fit a line)"
        assert abs(sum(self.p) - 1) < 1e-12 and abs(sum(self.prior) - 1) < 1e-12


# --------------------------------------------------------------------------
# the MSS: enumeration + native generator
# --------------------------------------------------------------------------


class LinewrapMSS:
    """Enumerated causal states of the line-wrap width mixture, with the
    native unifilar generator and prediction-space gauges."""

    def __init__(self, cfg: MssConfig):
        self.cfg = cfg
        self.widths = np.arange(cfg.w0, cfg.w1 + 1)
        self.n_w = len(self.widths)
        self.pi_w = np.asarray(cfg.prior, float)
        self.tok = np.asarray(cfg.tok, int)
        self.p = np.asarray(cfg.p, float)
        self.n = len(self.tok)
        self.cmax = int(self.tok.max())
        self.A = self.n + 1
        self.NL = self.n
        # cumulative prior mass:  cum[i] = sum(pi_w[:i]);  M(a,b) over widths
        self._cum = np.concatenate([[0.0], np.cumsum(self.pi_w)])
        # positive-support widths (for interval canonicalization)
        self._pos = self.pi_w > 0
        # overflow counts OC[t, wi] = sum_k p_k * 1[t + c_k > w]  (prob weight)
        tmax = cfg.w1 + self.cmax + 2
        grid = (np.arange(tmax)[:, None, None] + self.tok[None, None, :]
                > self.widths[None, :, None])
        self.OCp = (grid * self.p[None, None, :]).sum(axis=2)   # (tmax, n_w) prob-weighted
        self.OCb = grid                                          # (tmax, n_w, n) bool
        self._build()

    # ---- prior interval mass ------------------------------------------------
    def M(self, a, b):
        """Prior mass of widths in [a, b] (clipped to the support grid)."""
        a = max(a, self.cfg.w0)
        b = min(b, self.cfg.w1)
        if a > b:
            return 0.0
        return float(self._cum[b - self.cfg.w0 + 1] - self._cum[a - self.cfg.w0])

    def _canon(self, t, lo, hi, pend):
        """Canonical causal-state label: shrink the interval to positive-prior
        widths (no-op for full-support priors); pending intervals additionally
        cannot extend past t + cmax - 1 (a newline proves some token overflowed)."""
        if pend:
            hi = min(hi, t + self.cmax - 1)
        i0, i1 = lo - self.cfg.w0, hi - self.cfg.w0
        i0 = max(i0, 0)
        i1 = min(i1, self.n_w - 1)
        while i0 <= i1 and not self._pos[i0]:
            i0 += 1
        while i1 >= i0 and not self._pos[i1]:
            i1 -= 1
        assert i0 <= i1, "empty posterior interval (unreachable state)"
        return (int(t), int(i0 + self.cfg.w0), int(i1 + self.cfg.w0), bool(pend))

    # ---- exact posterior + predictive --------------------------------------
    def belief(self, state):
        """Width posterior b(w) on the grid: prior restricted to [L, U]
        (staircase-weighted by overflow probability in pending mode)."""
        t, lo, hi, pend = state
        b = np.zeros(self.n_w)
        i0, i1 = lo - self.cfg.w0, hi - self.cfg.w0
        b[i0:i1 + 1] = self.pi_w[i0:i1 + 1]
        if pend:
            b[i0:i1 + 1] *= self.OCp[t, i0:i1 + 1]
        s = b.sum()
        assert s > 0
        return b / s

    def predictive(self, state):
        """Exact next-symbol law P(x | s) = [P(tok_0..n-1), P(newline)]."""
        t, lo, hi, pend = state
        pv = np.zeros(self.A)
        if not pend:
            mass = self.M(lo, hi)
            for k in range(self.n):
                pv[k] = self.p[k] * self.M(max(lo, t + int(self.tok[k])), hi) / mass
            pv[self.NL] = sum(self.p[k] * self.M(lo, min(hi, t + int(self.tok[k]) - 1))
                              for k in range(self.n)) / mass
        else:
            for k in range(self.n):
                pv[k] = self.p[k] * self.M(lo, min(hi, t + int(self.tok[k]) - 1))
            pv /= pv.sum()
        return pv

    def successors(self, state):
        """Unifilar transitions: [(symbol, prob, next_state)] with prob > 0."""
        t, lo, hi, pend = state
        pv = self.predictive(state)
        outs = []
        if not pend:
            for k in range(self.n):
                if pv[k] > 0:
                    ck = int(self.tok[k])
                    outs.append((k, pv[k], self._canon(t + ck, max(lo, t + ck), hi, False)))
            if pv[self.NL] > 0:
                outs.append((self.NL, pv[self.NL], self._canon(t, lo, hi, True)))
        else:
            for k in range(self.n):
                if pv[k] > 0:
                    ck = int(self.tok[k])
                    outs.append((k, pv[k], self._canon(ck, lo, min(hi, t + ck - 1), False)))
        return outs

    # ---- enumeration + sparse generator -------------------------------------
    def _build(self):
        init = self._canon(0, self.cfg.w0, self.cfg.w1, False)
        seen, queue = {init}, deque([init])
        while queue:
            s = queue.popleft()
            for _, _, ns in self.successors(s):
                if ns not in seen:
                    seen.add(ns)
                    queue.append(ns)
        self.states = sorted(seen, key=lambda s: (s[3], s[0], s[1], s[2]))
        self.N = len(self.states)
        self.idx = {s: i for i, s in enumerate(self.states)}
        self.init = init
        self.pending = np.array([s[3] for s in self.states])
        self.tlu = np.array([(s[0], s[1], s[2]) for s in self.states], float)

        src = [[] for _ in range(self.A)]
        dst = [[] for _ in range(self.A)]
        prb = [[] for _ in range(self.A)]
        self.emis = np.zeros((self.N, self.A))
        for s in self.states:
            i = self.idx[s]
            for x, pr, ns in self.successors(s):
                src[x].append(i)
                dst[x].append(self.idx[ns])
                prb[x].append(pr)
                self.emis[i, x] += pr
        self.Tx = [sp.csr_matrix((prb[x], (src[x], dst[x])), shape=(self.N, self.N))
                   for x in range(self.A)]
        self.Tn = sum(self.Tx[1:], self.Tx[0])
        self.Ttok = self.Tn - self.Tx[self.NL]
        row = np.asarray(self.Tn.sum(axis=1)).ravel()
        assert np.allclose(row, 1.0, atol=1e-12), "generator not row-stochastic"

        # per-state channels — vectorized via prior prefix sums for normal
        # mode; the (few) pending staircases are looped exactly.
        w0 = self.cfg.w0
        cum1 = np.concatenate([[0.0], np.cumsum(self.pi_w * self.widths)])
        plogp = np.where(self.pi_w > 0, self.pi_w * np.log(self.pi_w + 1e-300), 0.0)
        cumH = np.concatenate([[0.0], np.cumsum(plogp)])
        i0 = self.tlu[:, 1].astype(int) - w0
        i1 = self.tlu[:, 2].astype(int) - w0
        mass = self._cum[i1 + 1] - self._cum[i0]
        self.Ew = (cum1[i1 + 1] - cum1[i0]) / mass
        ent = np.log(mass) - (cumH[i1 + 1] - cumH[i0]) / mass
        for i in np.flatnonzero(self.pending):
            b = self.belief(self.states[i])
            self.Ew[i] = b @ self.widths
            ent[i] = -np.sum(np.where(b > 0, b * np.log(b + 1e-300), 0.0))
        self.chan = {
            "t (chars into line)": self.tlu[:, 0],
            "L": self.tlu[:, 1],
            "U": self.tlu[:, 2],
            "E[w | s]": self.Ew,
            "uncertainty U - L": self.tlu[:, 2] - self.tlu[:, 1],
            "chars remaining E[w]-t": self.Ew - self.tlu[:, 0],
            "P(newline next)": self.emis[:, self.NL],
            "progress t / E[w]": np.clip(self.tlu[:, 0] / np.maximum(self.Ew, 1e-9), 0, 1.2),
            "posterior entropy": ent,
            "pending": self.pending.astype(float),
        }

    # ---- gauges --------------------------------------------------------------
    def card(self, H, dtype=np.float64):
        """Forecast card C[s, h, x] = P(X_{h+1} = x | s), h = 0..H-1. The
        sweep runs in float64; dtype only sets the storage (float32 halves
        memory for big state sets)."""
        V = self.emis.copy()                       # T_x tau stacked: (N, A)
        out = np.empty((self.N, H, self.A), dtype=dtype)
        for h in range(H):
            out[:, h, :] = V
            V = self.Tn @ V
        return out

    def first_passage(self, H, dtype=np.float64):
        """F[s, h] = P(first newline exactly at step h+1 | s); rows sum to
        <= 1 (tail = P(no newline within H))."""
        u = self.emis[:, self.NL].copy()
        out = np.empty((self.N, H), dtype=dtype)
        for h in range(H):
            out[:, h] = u
            u = self.Ttok @ u
        return out

    def joint_features(self, D, rows=None, gamma=1.0, dtype=np.float32):
        """The FULL JOINT over a D-token window: one column per word v with
        1 <= |v| <= D holding gamma^|v| * P(v | s) — every correlation within
        the horizon, sum_l A^l columns. Computed matrix-free by a column DFS
        (u_v = T_x u_suffix), so memory stays O(N) per word; `rows` optionally
        restricts the returned rows (the sweep itself is always global)."""
        take = np.arange(self.N) if rows is None else np.asarray(rows)
        n_cols = sum(self.A**l for l in range(1, D + 1))
        out = np.empty((len(take), n_cols), dtype=dtype)
        col = 0

        def rec(u, depth):
            nonlocal col
            for x in range(self.A):
                ux = gamma * (self.Tx[x] @ u)
                out[:, col] = ux[take]
                col += 1
                if depth < D:
                    rec(ux, depth + 1)

        rec(np.ones(self.N), 1)
        assert col == n_cols
        return out

    # ---- (c, w) centroids: exact occupancy of the truth x MSS joint chain ----
    def _truth_edges(self):
        """Lazy per-symbol edge arrays for the truth x MSS flow from normal
        sources: fit edges src -> succ_k(src), wrap-COMPOSITE edges
        src -> succ_k(succ_NL(src)) (the two-step newline detour collapsed so
        the chain lives on MSS indices alone), and the pending target
        succ_NL(src) for pending-occupancy accounting."""
        if hasattr(self, "_te"):
            return self._te
        dst_of = []
        for x in range(self.A):
            Ax = self.Tx[x]
            cnt = np.diff(Ax.indptr)
            assert cnt.max() <= 1, "unifilar generator expected"
            d = np.full(self.N, -1, np.int64)
            nz = cnt == 1
            d[nz] = Ax.indices[Ax.indptr[:-1][nz]]
            dst_of.append(d)
        nm = np.flatnonzero(~self.pending)
        te = dict(
            src=nm,
            t=self.tlu[nm, 0].astype(int),
            L=self.tlu[nm, 1].astype(int),
            U=self.tlu[nm, 2].astype(int),
            fit_dst=[dst_of[k][nm] for k in range(self.n)],
            nl_dst=dst_of[self.NL][nm],
        )
        comp = []
        for k in range(self.n):
            cd = np.full(len(nm), -1, np.int64)
            has = te["nl_dst"] >= 0
            cd[has] = dst_of[k][te["nl_dst"][has]]
            comp.append(cd)
        te["comp_dst"] = comp
        self._te = te
        return te

    def occupancy(self, w, T_ctx=512, t_skip=0, skip_lines=0):
        """Exact average state distribution over the pooled positions of a
        length-T_ctx document of the truth x MSS chain for true width w.

        Warmup filters (both exact):
          t_skip      drop positions < t_skip (position-count warmup);
          skip_lines  drop every position before `skip_lines` full lines have
                      completed — the chain is augmented with a saturating
                      line counter (levels 0..skip_lines), and only the
                      top level is pooled.

        Returns (occ_normal, occ_pending) over MSS indices, normalized by the
        post-t_skip position count (so with skip_lines > 0 the totals sum to
        the expected fraction of positions that are past the warmup lines).
        """
        w = int(w)
        assert self.cfg.w0 <= w <= self.cfg.w1 and self.pi_w[w - self.cfg.w0] > 0
        assert 0 <= t_skip < T_ctx
        te = self._truth_edges()
        compat = (te["L"] <= w) & (te["U"] >= w)
        R = {"F": [], "C": [], "P": []}
        for k in range(self.n):
            ck = int(self.tok[k])
            fit = compat & (te["t"] + ck <= w)
            wrap = compat & (te["t"] + ck > w)
            assert (te["fit_dst"][k][fit] >= 0).all()
            assert (te["comp_dst"][k][wrap] >= 0).all()
            R["F"].append((te["fit_dst"][k][fit], te["src"][fit]))
            R["C"].append((te["comp_dst"][k][wrap], te["src"][wrap]))
            R["P"].append((te["nl_dst"][wrap], te["src"][wrap]))

        def csr(pairs):
            rows = np.concatenate([r for r, _ in pairs])
            cols = np.concatenate([c for _, c in pairs])
            vals = np.concatenate([np.full(len(r), self.p[k])
                                   for k, (r, _) in enumerate(pairs)])
            return sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))

        FitT, CompT, PendT = csr(R["F"]), csr(R["C"]), csr(R["P"])
        # line-counter levels 0..LV (top level = warmed up, the only one pooled);
        # a wrap from level l occupies pending at level l+1 and lands at l+1.
        LV = int(skip_lines)
        v = [np.zeros(self.N) for _ in range(LV + 1)]
        u = [np.zeros(self.N) for _ in range(LV + 1)]   # in flight, lands next step
        v[0][self.idx[self.init]] = 1.0
        occ_n = np.zeros(self.N)
        occ_p = np.zeros(self.N)
        for tau in range(T_ctx):
            if tau >= t_skip:
                occ_n += v[LV]
            if tau + 1 >= t_skip and tau + 1 < T_ctx:
                pool_p = PendT @ v[LV]                  # wraps from LV stay level LV+1->LV
                if LV >= 1 and v[LV - 1].any():
                    pool_p += PendT @ v[LV - 1]         # wraps from LV-1 reach level LV
                occ_p += pool_p
            nv = [None] * (LV + 1)
            nu = [np.zeros(self.N) for _ in range(LV + 1)]
            for lv in range(LV + 1):
                if v[lv].any() or u[lv].any():
                    nv[lv] = FitT @ v[lv] + u[lv]
                else:
                    nv[lv] = v[lv]
                if v[lv].any():
                    nu[min(lv + 1, LV)] += CompT @ v[lv]
            v, u = nv, nu
        tot = sum(x.sum() for x in v) + sum(x.sum() for x in u)
        assert abs(tot - 1.0) < 1e-9, "chain mass not conserved"
        n_pool = T_ctx - t_skip
        occ_n /= n_pool
        occ_p /= n_pool
        return occ_n, occ_p

    def cw_centroids(self, feats: dict, T_ctx=512, t_skip=0, skip_lines=0,
                     skip_chars=0, widths=None, min_mass=1e-6):
        """Exact (c, w) centroids of each feature matrix in `feats`
        (name -> (N, d) array), grouped by chars-into-line c = t over
        normal-mode occupancy for each true width w (optionally a subset).

        Warmup filters: t_skip / skip_lines act on the occupancy pool (see
        occupancy); skip_chars drops the first `skip_chars` characters of
        every line (bins with c < skip_chars — exact, since c is the state's
        own counter).

        Returns dict with per-bin arrays: w, c, mass, and for each feature
        name the (n_bins, d) centroid matrix, plus occupancy-averaged
        channels (P(newline next), chars remaining w - c, progress c / w).
        """
        t_of = self.tlu[:, 0].astype(int)
        tmax = int(t_of.max()) + 1
        use_w = self.widths[self._pos] if widths is None else np.asarray(widths, int)
        meta_w, meta_c, meta_m, Wts = [], [], [], []
        for w in use_w:
            occ_n, _ = self.occupancy(int(w), T_ctx, t_skip=t_skip,
                                      skip_lines=skip_lines)
            if skip_chars:
                occ_n = occ_n.copy()
                occ_n[t_of < skip_chars] = 0.0
            mass_c = np.bincount(t_of, weights=occ_n, minlength=tmax)
            cs = np.flatnonzero(mass_c >= min_mass)
            crank = np.full(tmax, -1)
            crank[cs] = np.arange(len(cs))
            nz = np.flatnonzero(occ_n > 0)
            nz = nz[crank[t_of[nz]] >= 0]
            Wt = sp.csr_matrix((occ_n[nz] / mass_c[t_of[nz]],
                                (crank[t_of[nz]], nz)), shape=(len(cs), self.N))
            Wts.append(Wt)
            meta_w += [int(w)] * len(cs)
            meta_c += [int(c) for c in cs]
            meta_m += [float(mass_c[c]) for c in cs]
        Wt = sp.vstack(Wts).tocsr()
        out = {
            "w": np.array(meta_w, float),
            "c": np.array(meta_c, float),
            "mass": np.array(meta_m, float),
        }
        for name, F in feats.items():
            Fm = np.asarray(F).reshape(self.N, -1)
            Wm = Wt if Fm.dtype == np.float64 else Wt.astype(Fm.dtype)
            out[name] = np.asarray(Wm @ Fm, dtype=np.float64)
        out["P(newline next)"] = Wt @ self.emis[:, self.NL]
        out["chars remaining w-c"] = out["w"] - out["c"]
        out["progress c/w"] = out["c"] / out["w"]
        out["E[w|s] - w (belief bias)"] = Wt @ self.Ew - out["w"]
        return out


# --------------------------------------------------------------------------
# metrics on cards
# --------------------------------------------------------------------------


def centered_logits(P, alpha=1e-9, axis=-1):
    """Centered logits with uniform smoothing p~ = (1-a) p + a/A."""
    P = np.asarray(P, float)
    A = P.shape[axis]
    L = np.log((1 - alpha) * np.clip(P, 0, None) + alpha / A)
    return L - L.mean(axis=axis, keepdims=True)


def discount(C, gamma):
    """Geometric horizon weighting gamma^h along axis 1 of (N, H, ...) / (N, H)."""
    g = gamma ** np.arange(C.shape[1])
    return C * (g[None, :, None] if C.ndim == 3 else g[None, :])


def nl_boost(cards, NL, beta):
    """Full card with the newline channel scaled by beta — the metric dial
    'how much do distances care about newline-prediction differences'."""
    F = cards.copy()
    F[:, :, NL] *= beta
    return F


# --------------------------------------------------------------------------
# PCA + diagnostics
# --------------------------------------------------------------------------


def pca_view(F, n_pcs=8, fit_mask=None, fit_F=None):
    """PCA scores for all rows of F. The basis is fitted on fit_F if given,
    else on F[fit_mask] (else all of F). Returns (scores, evr, basis) with
    basis = (mean, Vt) so other point sets can be projected into the view."""
    F = np.nan_to_num(np.asarray(F, float).reshape(len(F), -1))
    if fit_F is not None:
        Ff = np.nan_to_num(np.asarray(fit_F, float).reshape(len(fit_F), -1))
    else:
        Ff = F if fit_mask is None else F[fit_mask]
    mean = Ff.mean(0)
    _, s, Vt = np.linalg.svd(Ff - mean, full_matrices=False)
    k = int(min(n_pcs, Vt.shape[0]))
    evr = (s**2 / max((s**2).sum(), 1e-300))[:k]
    return (F - mean) @ Vt[:k].T, evr, (mean, Vt[:k])


def spectrum_stats(X, label=""):
    """(evr, rank, dims@90%, dims@99%) of the centered sample; printed."""
    Xc = np.asarray(X, float).reshape(len(X), -1)
    Xc = Xc - Xc.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    evr = s**2 / max((s**2).sum(), 1e-300)
    cum = np.cumsum(evr)
    k90 = int((cum < 0.90).sum()) + 1
    k99 = int((cum < 0.99).sum()) + 1
    rank = int((s > 1e-10 * s[0]).sum())
    if label:
        print(f"  {label:42s} rank {rank:4d}, 90%/99% @ {k90:3d}/{k99:3d}, "
              f"evr {np.round(evr[:5], 3)}")
    return evr, rank, k90, k99


def separation(F, mask_a, mask_b):
    """||centroid(a) - centroid(b)|| / RMS spread — how far apart two state
    families sit in embedding F (e.g. line-start vs about-to-wrap)."""
    X = np.asarray(F, float).reshape(len(F), -1)
    Xc = X - X.mean(0)
    rms = np.sqrt((Xc**2).sum(1).mean())
    return float(np.linalg.norm(X[mask_a].mean(0) - X[mask_b].mean(0)) / (rms + 1e-12))


def between_frac(X, labels):
    """Between-group variance fraction of point cloud X under a grouping
    label: ~1.0 means the geometry collapses onto that coordinate (equal-label
    points merge)."""
    X = np.asarray(X, float).reshape(len(X), -1)
    Xc = X - X.mean(0)
    tot = (Xc**2).sum()
    btw = 0.0
    for v in np.unique(labels):
        m = labels == v
        btw += m.sum() * ((X[m].mean(0) - X.mean(0)) ** 2).sum()
    return btw / max(tot, 1e-300)


# --------------------------------------------------------------------------
# validation: brute-force mixture filter + presentation independence
# --------------------------------------------------------------------------


def width_hmm(w, tok, p):
    """Exact single-width line-wrap HMM tensor T[x, from, to]: positions
    0..w then one buffer per token; newline last symbol."""
    tok = [int(c) for c in tok]
    n = len(tok)
    d = w + 1 + n
    T = np.zeros((n + 1, d, d))
    for i in range(w + 1):
        for k, ck in enumerate(tok):
            if i + ck <= w:
                T[k, i, i + ck] = p[k]
            else:
                T[n, i, w + 1 + k] = p[k]
    for k, ck in enumerate(tok):
        T[k, w + 1 + k, ck] = 1.0
    return T


def validate_against_bruteforce(mss: LinewrapMSS, n_roll=20, T_len=200, seed=0):
    """Filter random rollouts with the exact per-width mixture — all widths
    swept at once in one padded (n_w, positions+buffers) tensor — and compare
    every next-symbol law against the MSS predictive. Returns max abs error."""
    rng = np.random.default_rng(seed)
    w1 = mss.cfg.w1
    ws = mss.widths.astype(int)
    n_w, n, npos = len(ws), mss.n, w1 + 1
    # fits[wi, i, k] = 1[i + c_k <= w_wi]; positions i > w_wi never occupied
    fits = (np.arange(npos)[None, :, None] + mss.tok[None, None, :]
            <= ws[:, None, None])
    F1 = fits * mss.p[None, None, :]
    O1 = (~fits) * mss.p[None, None, :]
    succ = {}
    for s in mss.states:
        for x, _, ns in mss.successors(s):
            succ[(s, x)] = ns
    err = 0.0
    for _ in range(n_roll):
        eta = np.zeros((n_w, npos + n))
        eta[:, 0] = mss.pi_w                     # width prior, fresh line
        s = mss.init
        for _ in range(T_len):
            pos, buf = eta[:, :npos], eta[:, npos:]
            bf = np.concatenate([np.einsum("wi,wik->k", pos, F1) + buf.sum(0),
                                 [np.einsum("wi,wik->", pos, O1)]])
            pv = mss.predictive(s)
            err = max(err, float(np.abs(pv - bf / bf.sum()).max()))
            x = int(rng.choice(mss.A, p=pv))
            new = np.zeros_like(eta)
            if x < n:                            # token: shift + buffer release
                ck = int(mss.tok[x])
                new[:, ck:npos] = pos[:, :npos - ck] * F1[:, :npos - ck, x]
                new[:, ck] += buf[:, x]
            else:                                # newline: overflow into buffers
                new[:, npos:] = np.einsum("wi,wik->wk", pos, O1)
            eta = new / new.sum()
            s = succ[(s, x)]
    return err


def presentation_independence(mss: LinewrapMSS, cards, n_check=300, seed=0):
    """MSS-native card row == prior-weighted per-width HMM card mixture, for a
    sample of normal-mode states (accumulated width-by-width so nothing large
    is materialized). Returns (max abs error, n checked)."""
    H = cards.shape[1]
    rng = np.random.default_rng(seed)
    nm_idx = np.flatnonzero(~mss.pending)
    take = rng.choice(nm_idx, size=min(n_check, len(nm_idx)), replace=False)
    T_of = mss.tlu[take, 0].astype(int)
    L_of = mss.tlu[take, 1].astype(int)
    U_of = mss.tlu[take, 2].astype(int)
    bmass = mss._cum[U_of - mss.cfg.w0 + 1] - mss._cum[L_of - mss.cfg.w0]
    mix = np.zeros((len(take), H, mss.A))
    for w in mss.widths[mss._pos]:
        w = int(w)
        sel = (L_of <= w) & (U_of >= w)
        if not sel.any():
            continue
        T = width_hmm(w, mss.tok, mss.p)
        V = np.stack([T[x].sum(1) for x in range(mss.A)], axis=1)
        Tn = T.sum(0)
        C = np.empty((T.shape[1], H, mss.A))
        for h in range(H):
            C[:, h, :] = V
            V = Tn @ V
        pi_w = mss.pi_w[w - mss.cfg.w0]
        mix[sel] += (pi_w / bmass[sel])[:, None, None] * C[T_of[sel]]
    err = float(np.abs(mix - np.asarray(cards[take], np.float64)).max())
    return err, len(take)


# --------------------------------------------------------------------------
# interactive explorer (self-contained HTML, Plotly via CDN)
# --------------------------------------------------------------------------

_TEMPLATE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
 body{font-family:system-ui,sans-serif;margin:12px;color:#222}
 .ctrl{display:inline-block;margin-right:14px;font-size:13px;margin-bottom:4px}
 select{font-size:13px} #plot{width:100%;height:84vh} #info{color:#777;font-size:12px}
 h3{margin:4px 0 8px 0}
</style></head><body>
<h3>__TITLE__</h3>
<div id="controls">
 <span class="ctrl">View <select id="ds"></select></span>
 <span class="ctrl">X <select id="px"></select></span>
 <span class="ctrl">Y <select id="py"></select></span>
 <span class="ctrl">Z <select id="pz"></select></span>
 <span class="ctrl">Color <select id="color"></select></span>
 <span class="ctrl"><label><input type="checkbox" id="lines" checked> connect traces</label></span>
 <span class="ctrl" id="skipwrap" style="display:none">
   <label><input type="checkbox" id="skip"> <span id="skiplabel"></span></label></span>
 <span id="info"></span>
</div>
<div id="plot"></div>
<script>
const D = __DATA__;
const POOLS = D.pools, hasAlt = !!POOLS.alt;
const ds=document.getElementById('ds'), px=document.getElementById('px'),
      py=document.getElementById('py'), pz=document.getElementById('pz'),
      color=document.getElementById('color'), info=document.getElementById('info'),
      lines=document.getElementById('lines'), skip=document.getElementById('skip');
if(hasAlt){ document.getElementById('skipwrap').style.display='inline-block';
  document.getElementById('skiplabel').textContent=POOLS.alt.label; }
function pool(){ return (hasAlt && skip.checked) ? POOLS.alt : POOLS.base; }
Object.keys(POOLS.base.views).forEach(k=>{const o=document.createElement('option');
  o.value=k;o.textContent=k;ds.appendChild(o);});
(POOLS.base.given?['given colors']:[]).concat(Object.keys(POOLS.base.channels)).forEach(k=>{
  const o=document.createElement('option');o.value=k;o.textContent=k;color.appendChild(o);});
color.value = D.default_color || color.options[0].value;
function fillPCs(keep){
  const d=pool().views[ds.value];
  [px,py,pz].forEach((sel,ax)=>{
    const prev=keep?+sel.value:null; sel.innerHTML='';
    for(let i=0;i<d.n_pcs;i++){const o=document.createElement('option');
      o.value=i;o.textContent='PC'+(i+1)+' ('+(100*d.explvar[i]).toFixed(1)+'%)';sel.appendChild(o);}
    sel.value=(prev!==null&&prev<d.n_pcs)?prev:[0,1,2][ax];
  });
}
function render(){
  const P=pool(), d=P.views[ds.value], xi=+px.value, yi=+py.value, zi=+pz.value;
  const X=d.scores.map(r=>r[xi]), Y=d.scores.map(r=>r[yi]), Z=d.scores.map(r=>r[zi]);
  const traces=[];
  if(d.bg){ traces.push({type:'scatter3d',mode:'markers',
    x:d.bg.map(r=>r[xi]),y:d.bg.map(r=>r[yi]),z:d.bg.map(r=>r[zi]),
    marker:{size:2.2,color:'#b8b8b8',opacity:0.25},hoverinfo:'skip',showlegend:false}); }
  let mcolor, scale=null, cmin=null, cmax=null;
  if(color.value==='given colors'){ mcolor=P.given; }
  else { const c=P.channels[color.value]; mcolor=c;
    cmin=c[0]; cmax=c[0];
    for(const v of c){ if(v<cmin)cmin=v; if(v>cmax)cmax=v; }
    scale=D.scales[color.value]||'Viridis'; }
  const mk=(idx,first)=>{
    const m={size:d.group?4.5:3.2,opacity:0.95,
             color:Array.isArray(mcolor)?idx.map(i=>mcolor[i]):mcolor};
    if(scale){m.colorscale=scale;m.cmin=cmin;m.cmax=cmax;
      if(first){m.showscale=true;m.colorbar={title:{text:color.value,side:'right'},len:0.6,thickness:14};}}
    return m; };
  if(!d.group){
    const idx=[...Array(X.length).keys()];
    traces.push({type:'scatter3d',mode:'markers',x:X,y:Y,z:Z,marker:mk(idx,true),
      text:idx.map(i=>P.hover[i]),hoverinfo:'text',showlegend:false});
  } else {
    const gids=[...new Set(d.group)]; let first=true;
    for(const g of gids){
      const idx=[]; d.group.forEach((v,i)=>{if(v===g)idx.push(i);});
      traces.push({type:'scatter3d',
        mode:lines.checked?'lines+markers':'markers',
        x:idx.map(i=>X[i]),y:idx.map(i=>Y[i]),z:idx.map(i=>Z[i]),
        line:{color:'#999',width:2.5},marker:mk(idx,first),
        text:idx.map(i=>P.hover[i]),hoverinfo:'text',showlegend:false});
      first=false; }
  }
  Plotly.react('plot',traces,
    {margin:{l:0,r:0,t:0,b:0},scene:{aspectmode:'data',
      xaxis:{title:'PC'+(xi+1)},yaxis:{title:'PC'+(yi+1)},zaxis:{title:'PC'+(zi+1)}}});
  info.textContent=X.length+' __POINTS__ — '+P.label
    +(d.bg?(' (+'+d.bg.length+' faint states)'):'');
}
ds.onchange=()=>{fillPCs(true);render();};
const ctrls=[px,py,pz,color,lines];
if(hasAlt) ctrls.push(skip);
ctrls.forEach(s=>s.onchange=render);
if(hasAlt) skip.onchange=()=>{fillPCs(true);render();};
fillPCs(false); render();
</script></body></html>"""


def make_view(F, n_pcs=8, fit_mask=None, fit_F=None, group=None, bg_F=None):
    """One explorer view: PCA of feature rows F, basis fitted on fit_F /
    F[fit_mask] / F. group: per-point ids connected as polylines (points must
    already be in draw order). bg_F: a *separate* feature matrix (same feature
    space) drawn as a faint unlabeled cloud — e.g. the raw state manifold
    behind (c, w) centroids."""
    scores, evr, (mean, Vt) = pca_view(F, n_pcs=n_pcs, fit_mask=fit_mask, fit_F=fit_F)
    view = dict(scores=np.round(scores, 4).tolist(),
                explvar=np.round(evr, 4).tolist(), n_pcs=int(scores.shape[1]),
                group=None if group is None else [int(g) for g in group], bg=None)
    if bg_F is not None:
        B = np.nan_to_num(np.asarray(bg_F, float).reshape(len(bg_F), -1))
        view["bg"] = np.round((B - mean) @ Vt.T, 4).tolist()
    return view


def _pool_payload(views, channels, hover, given, label):
    return dict(
        views=views,
        channels={k: np.round(np.asarray(v, float), 5).tolist() for k, v in channels.items()},
        hover=list(hover),
        given=list(given) if given is not None else None,
        label=label,
    )


def export_explorer(path, title, views, channels, hover, given=None,
                    scales=None, default_color=None, points_word="points",
                    base_label="all positions", alt=None):
    """Self-contained HTML explorer: named views x named color channels.
    `alt` optionally holds a second point pool (same view/channel names) shown
    behind a checkbox — dict(views, channels, hover, given, label); used for
    the warmup-filtered occupancy pool."""
    import json
    from pathlib import Path
    pools = {"base": _pool_payload(views, channels, hover, given, base_label)}
    if alt is not None:
        assert set(alt["views"]) == set(views), "alt pool must mirror view names"
        pools["alt"] = _pool_payload(alt["views"], alt["channels"], alt["hover"],
                                     alt.get("given"), alt["label"])
    payload = dict(pools=pools, scales=scales or {}, default_color=default_color)
    html = (_TEMPLATE.replace("__DATA__", json.dumps(payload))
            .replace("__TITLE__", title).replace("__POINTS__", points_word))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html)
    print(f"  wrote {path}")


def eric_colors(frac, wval, w0, w1):
    """The 2-D progress x width colormap used across the line-wrap work:
    hue = progress (blue -> red), lightness = width (light -> dark)."""
    import colorsys
    out = []
    for f, w in zip(frac, wval):
        hue = (1 - float(np.clip(f, 0, 1))) * 240.0
        wf = float(np.clip((w - w0) / max(w1 - w0, 1e-9), 0, 1))
        r, g, b = colorsys.hls_to_rgb(hue / 360.0, (75 - 45 * wf) / 100.0, 0.80)
        out.append(f"rgb({int(255*r)},{int(255*g)},{int(255*b)})")
    return out
