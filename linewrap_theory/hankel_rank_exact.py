# Exact check of the Hankel rank of a whole mixture of line-wrap machines, for the table of the appendix
# "Minimal linear dimension of the line-wrap process". hankel_rank.py takes a mixture's rank as the sum of its
# single-width ranks; this script computes it on the mixture machine itself, with no split by width.
#
# The mixture: widths W0..W1 drawn uniformly; each width's machine is the appendix's HMM (as in hankel_rank.py)
# started from its stationary distribution; the mixture machine is their block-diagonal sum, started from
# (pi_w eta_w)_w. Token lengths 2-8 with uniform probabilities, or 1-15 at Gemma-2-9B's frequencies
# (data/wc_empirical_plen.json, normalized, as exact rationals).
#
# Method: H[h, f] = eta T_h T_f 1, so rank H = rank(F G^T), with F a basis of the reachable space (all row
# vectors eta T_h) and G a basis of the observable space (all column vectors T_f 1). Both come from an exact
# Krylov search, and the rank of F G^T from Gaussian elimination, all modulo the prime Q = 524287. A rank modulo
# a prime is a lower bound on the rank over the rationals. With token lengths 1-15 the rank is also at most
# sum_w (w + 15): H = sum_w pi_w H_w, and each H_w has rank at most its number of reachable states (S_0 is never
# occupied). A result equal to that bound is therefore exact.
#
# Results (widths 20-150): token lengths 1-15, rank 13,100 = sum_w (w + 15), with reachable and observable
# dimensions 13,100; token lengths 2-8, rank 11,790, the value in the table, with reachable and observable
# dimensions 11,921.
#
# Exactness in float64: residues are below Q < 2^20 and no dot product has more than 2^53 / Q^2 = 32,767 terms,
# so BLAS sums are exact integers before the reduction mod Q. This limits the mixture to 32,767 states.
#
# Inputs: data/wc_empirical_plen.json (for --lengths gemma).
# Output: the result as one JSON line (also written to --out), after progress lines for the two searches.
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/hankel_rank_exact.py --widths 20 150 --lengths gemma
#   uv run --project linewrap_theory linewrap_theory/hankel_rank_exact.py --widths 20 150 --lengths 2-8
#   uv run --project linewrap_theory linewrap_theory/hankel_rank_exact.py --selftest
# CPU only. Widths 20-40 take about a second and widths 20-80 about 20 s on a laptop; widths 20-150 took 46 min
# (lengths 1-15) and 31 min (lengths 2-8) on a 16-CPU server, with about 7 GB of memory. On a server, set
# OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to the number of CPUs you have.

import argparse
import json
import os
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def gemma_lengths():
    """Gemma-2-9B's token lengths 1-15 and their frequencies, normalized, as exact (numerator, denominator)"""
    e = json.load(open(os.path.join(HERE, "data", "wc_empirical_plen.json")))
    xs = [Fraction(str(v)) for v in e["p"]]; s = sum(xs); ps = [x / s for x in xs]
    return tuple(e["chars"]), [p.numerator for p in ps], [p.denominator for p in ps]


def inv(a, Q):
    return pow(int(a) % Q, Q - 2, Q)


def machine(w, lengths, num, den, Q):
    """token operators {sym: d x d residue matrix} of the width-w machine; probability of token k = num[k]/den[k]"""
    n = len(lengths); d = w + 1 + n
    pk = [(num[k] * inv(den[k], Q)) % Q for k in range(n)]
    T = {k: np.zeros((d, d)) for k in range(n)}; T["NL"] = np.zeros((d, d))
    for i in range(w + 1):
        for k, ck in enumerate(lengths):
            if i + ck <= w:
                T[k][i, i + ck] = pk[k]
            else:
                T["NL"][i, w + 1 + k] = pk[k]
    for k, ck in enumerate(lengths):
        T[k][w + 1 + k, ck] = 1.0
    return T


def solve_mod(A, b, Q):
    """a solution x of A x = b mod Q (A m x n, consistent), by Gauss-Jordan elimination"""
    M = np.concatenate([A % Q, (b % Q)[:, None]], axis=1)
    m, n = A.shape; r = 0; piv = []
    for c in range(n):
        nz = np.flatnonzero(M[r:, c])
        if nz.size == 0:
            continue
        p = r + nz[0]; M[[r, p]] = M[[p, r]]
        M[r] = (M[r] * inv(M[r, c], Q)) % Q
        col = M[:, c].copy(); col[r] = 0
        M = (M - np.outer(col, M[r])) % Q
        piv.append(c); r += 1
        if r == m:
            break
    x = np.zeros(n)
    for i, c in enumerate(piv):
        x[c] = M[i, -1]
    return x


def stationary(T, Q):
    P = sum(T.values()) % Q; d = P.shape[0]
    A = np.concatenate([(P.T - np.eye(d)) % Q, np.ones((1, d))], axis=0)
    b = np.zeros(d + 1); b[-1] = 1
    eta = solve_mod(A, b, Q)
    assert np.all((eta @ P - eta) % Q == 0) and eta.sum() % Q == 1, "stationary distribution check failed"
    return eta


def rref_rows(X, Q):
    """reduced row echelon form (mod Q) of the rows of X: (rows, pivot columns); zero rows dropped"""
    R = np.zeros((0, X.shape[1])); piv = []
    for v in X:
        if piv:
            v = (v - (v[piv] @ R) % Q) % Q
        nz = np.flatnonzero(v)
        if nz.size == 0:
            continue
        p = nz[0]; v = (v * inv(v[p], Q)) % Q
        if piv:
            R = (R - np.outer(R[:, p], v)) % Q
        R = np.vstack([R, v]); piv.append(p)
    return R, np.array(piv, dtype=int)


class Mixture:
    def __init__(self, widths, lengths, num, den, Q):
        self.Q = Q; self.blocks = []; D = 0
        for w in widths:
            T = machine(w, lengths, num, den, Q); eta = stationary(T, Q)
            self.blocks.append((D, len(eta), T, eta)); D += len(eta)
        self.D = D; self.syms = list(self.blocks[0][2].keys())
        piw = inv(len(widths), Q)
        self.eta = np.concatenate([(piw * b[3]) % Q for b in self.blocks])

    def step(self, V, s, right):
        """V T_s (right=True: rows of row vectors) or (T_s V^T)^T (right=False: rows of column vectors)"""
        Y = np.empty_like(V)
        for o, d, T, _ in self.blocks:
            M = T[s] if right else T[s].T
            Y[:, o:o + d] = (V[:, o:o + d] @ M) % self.Q
        return Y


def krylov(mix, start, right, cb=2048, log=print):
    """exact (mod Q) basis, in reduced row echelon form, of the smallest space that contains `start` and is
    closed under every token operator; returns the basis rows"""
    Q, D = mix.Q, mix.D
    basis = np.zeros((D, D)); piv = np.zeros(0, dtype=int); r = 0
    frontier = np.atleast_2d(start % Q); level = 0; t0 = time.time()
    while len(frontier):
        # candidates: the start vector, then every frontier vector times every token operator
        cands = [frontier] if level == 0 else (mix.step(frontier, s, right) for s in mix.syms)
        RL = np.zeros((0, D)); PL = []               # this level's new rows: RREF among themselves, 0 at old pivots
        for Y in cands:
            for a in range(0, len(Y), cb):
                X = Y[a:a + cb]
                if r:
                    X = (X - (X[:, piv] @ basis[:r]) % Q) % Q
                if PL:
                    X = (X - (X[:, PL] @ RL) % Q) % Q
                X = X[np.any(X != 0, axis=1)]
                if not len(X):
                    continue
                Rn, Pn = rref_rows(X, Q)
                if PL:
                    RL = (RL - (RL[:, Pn] @ Rn) % Q) % Q
                RL = np.vstack([RL, Rn]); PL = PL + list(Pn)
        if len(RL):                                   # clear the new pivot columns in the old rows, then append
            if r:
                basis[:r] = (basis[:r] - (basis[:r][:, PL] @ RL) % Q) % Q
            basis[r:r + len(RL)] = RL; piv = np.concatenate([piv, np.array(PL, dtype=int)]); r += len(RL)
        frontier = RL
        level += 1
        if level % 10 == 0 or not len(frontier):
            log(f"    {'reachable' if right else 'observable'} level {level}: dimension {r:,}  [{time.time()-t0:.0f} s]")
    return basis[:r]


def rank_mod(M, Q, nb=256):
    """rank of M modulo Q by blocked right-looking Gaussian elimination (on a float64 copy)"""
    M = np.array(M, dtype=np.float64) % Q
    m, n = M.shape; r = 0; c = 0
    while c < n and r < m:
        ce = min(c + nb, n); r0 = r; L = []
        for j in range(c, ce):
            if r >= m:
                break
            nz = np.flatnonzero(M[r:, j])
            if nz.size == 0:
                continue
            p = r + nz[0]
            if p != r:
                M[[r, p]] = M[[p, r]]
            mult = (M[r + 1:, j] * inv(M[r, j], Q)) % Q
            M[r + 1:, j:ce] = (M[r + 1:, j:ce] - np.outer(mult, M[r, j:ce])) % Q
            M[r + 1:, j] = mult
            L.append(j); r += 1
        k = r - r0
        if k and ce < n:
            Lc = np.array(L)
            for i in range(1, k):
                coef = M[r0 + i, Lc[:i]]
                if np.any(coef):
                    M[r0 + i, ce:] = (M[r0 + i, ce:] - (coef @ M[r0:r0 + i, ce:]) % Q) % Q
            if r < m:
                M[r:, ce:] = (M[r:, ce:] - (M[r:, Lc] @ M[r0:r, ce:]) % Q) % Q
        c = ce
    return r


def selftest():
    Q = 524287; rng = np.random.default_rng(0)
    for (m, n, k) in [(60, 50, 30), (300, 280, 250), (700, 650, 600), (500, 900, 450)]:
        X = rng.integers(0, Q, (m, k)).astype(float); Y = rng.integers(0, Q, (k, n)).astype(float)
        M = (X @ Y) % Q
        M[:, 5] = (M[:, 3] * 7 + M[:, 4]) % Q
        print(f"rank_mod {m}x{n} built with inner dimension {k}: {rank_mod(M, Q, nb=64)} (expect {k})")
    R, P = rref_rows(np.array([[0, 2, 4, 6], [0, 1, 2, 3], [1, 1, 1, 1.0]]), Q)
    print("rref rows:", len(R), "(expect 2)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs=2, default=[20, 150])
    ap.add_argument("--lengths", choices=["gemma", "2-8"], default="gemma")
    ap.add_argument("--prime", type=int, default=524287)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    Q = a.prime; t0 = time.time()
    lengths, num, den = gemma_lengths() if a.lengths == "gemma" else (tuple(range(2, 9)), [1] * 7, [7] * 7)
    widths = list(range(a.widths[0], a.widths[1] + 1))
    mix = Mixture(widths, lengths, num, den, Q)
    assert mix.D * (Q - 1) ** 2 < 2 ** 53, "dot products would not be exact in float64"
    print(f"mixture over widths {widths[0]}-{widths[-1]}, token lengths {a.lengths}: {mix.D:,} states, prime {Q}", flush=True)
    F = krylov(mix, mix.eta, right=True, log=lambda s: print(s, flush=True))
    G = krylov(mix, np.ones(mix.D), right=False, log=lambda s: print(s, flush=True))
    print(f"reachable dimension {len(F):,}, observable dimension {len(G):,}  [{time.time()-t0:.0f} s]", flush=True)
    M = (F @ G.T) % Q; del F, G
    rk = rank_mod(M, Q)
    upper = sum(w + len(lengths) for w in widths) if a.lengths == "gemma" else None
    res = dict(widths=a.widths, lengths=a.lengths, prime=Q, states=mix.D, rank_mod_prime=rk, upper_bound=upper,
               seconds=round(time.time() - t0, 1))
    print(json.dumps(res), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
