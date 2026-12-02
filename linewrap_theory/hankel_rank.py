# The table of the appendix "Minimal linear dimension of the line-wrap process": the number of states of
# the explicit line-wrap HMM and the rank of its Hankel matrix (the minimal dimension of any linear model of
# the process), for single widths and for mixtures over widths.
#
# The HMM for one width w and token lengths c_1..c_n (token k drawn with probability p_k) is the one written
# out in the appendix: w + 1 position states S_0..S_w and n buffer states B_0..B_{n-1}. From S_i a token k
# that fits (i + c_k <= w) is emitted and moves to S_{i + c_k}; one that does not fit emits a newline and
# moves to B_k, which then emits token k and moves to S_{c_k}. Documents start from the machine's stationary
# distribution, as in the process the toys are trained on (training/matrices.py, linewrap), so S_0, which
# only a document's very first token could leave, is never reached.
#
# The Hankel matrix H[h, f] = P(h f) factors through the states, H = F B with F the reachable row vectors
# eta_0 T_h and B the observable column vectors T_f 1, so its rank is the rank of F_basis @ B_basis, where the
# two bases span the reachable and observable subspaces (Krylov closure under the token operators). The rank of
# a mixture over widths is taken as the sum of the single-width ranks; --check-mixture W0 W1 computes a small
# mixture's rank directly, as one block-diagonal machine, and compares it with the sum (for widths 20-40 both
# are 735 with token lengths 2-8, and 945 with --gemma).
#
# Rows: widths 3, 20 and 150 alone; mixtures over widths 20-150 and 20-240, all with uniform token
# probabilities; and the mixture over widths 20-150 with Gemma-2-9B's version of the task, token lengths 1-15
# at the frequencies of data/wc_empirical_plen.json (normalized). The ranks do not depend on the probabilities
# (uniform ones give the same rank at every width checked).
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/hankel_rank.py
#   uv run --project linewrap_theory linewrap_theory/hankel_rank.py --check-mixture 20 40 [--gemma]
# CPU only. Takes about two minutes (most of it the widths up to 240 and the 15 token lengths).

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def gemma_lengths():
    """Gemma-2-9B's version of the task: token lengths 1-15 and their empirical probabilities (normalized)"""
    e = json.load(open(os.path.join(HERE, "data", "wc_empirical_plen.json")))
    p = np.array(e["p"], float)
    return tuple(e["chars"]), p / p.sum()


def linewrap_hmm(w, lengths, probs=None):
    """token-conditioned operators {symbol: (d x d) matrix} and the initial row vector of the width-w machine;
    symbols are the token indices 0..n-1 and "NL" (the newline)"""
    n = len(lengths); d = w + 1 + n
    probs = np.full(n, 1.0 / n) if probs is None else probs
    S = lambda i: i                     # noqa: E731  position states
    Bk = lambda k: w + 1 + k            # noqa: E731  buffer states
    T = {k: np.zeros((d, d)) for k in range(n)}; T["NL"] = np.zeros((d, d))
    for i in range(w + 1):
        for k, ck in enumerate(lengths):
            if i + ck <= w:
                T[k][S(i), S(i + ck)] += probs[k]
            else:
                T["NL"][S(i), Bk(k)] += probs[k]
    for k, ck in enumerate(lengths):
        T[k][Bk(k), S(ck)] = 1.0
    P = sum(T.values())                                   # the token-summed transition matrix
    vals, vecs = np.linalg.eig(P.T)
    eta = np.real(vecs[:, np.argmin(np.abs(vals - 1))]); eta = eta / eta.sum()   # stationary start
    return T, eta


def krylov(vectors, ops, tol=1e-10):
    """orthonormal basis of the smallest subspace that contains `vectors` and is closed under every op"""
    basis = []
    queue = [v for v in vectors]
    while queue:
        v = queue.pop()
        for b in basis:
            v = v - (b @ v) * b
        nv = np.linalg.norm(v)
        if nv > tol:
            v = v / nv
            basis.append(v)
            queue.extend(op @ v for op in ops)
    return np.array(basis)


def hankel_rank(T, eta, tol=1e-9):
    ops = list(T.values())
    F = krylov([eta], [op.T for op in ops])               # reachable rows: eta T_h, as columns of T^T
    Bm = krylov([np.ones(len(eta))], ops)                 # observable columns: T_f 1
    sv = np.linalg.svd(F @ Bm.T, compute_uv=False)
    rank = int((sv > tol * sv[0]).sum())
    gap = sv[rank] / sv[rank - 1] if rank < len(sv) else 0.0
    return rank, len(eta), gap


def single(w, lengths, probs=None):
    T, eta = linewrap_hmm(w, lengths, probs)
    return hankel_rank(T, eta)


def mixture_direct(widths, lengths, probs=None):
    """the mixture over widths as one block-diagonal machine (uniform prior over widths)"""
    blocks = [linewrap_hmm(w, lengths, probs) for w in widths]
    d = sum(len(eta) for _, eta in blocks)
    syms = list(blocks[0][0].keys())
    T = {s: np.zeros((d, d)) for s in syms}; eta = np.zeros(d); o = 0
    for Tw, ew in blocks:
        m = len(ew)
        for s in syms:
            T[s][o:o + m, o:o + m] = Tw[s]
        eta[o:o + m] = ew / len(widths); o += m
    return hankel_rank(T, eta)


if __name__ == "__main__":
    if "--check-mixture" in sys.argv:
        i = sys.argv.index("--check-mixture"); w0, w1 = int(sys.argv[i + 1]), int(sys.argv[i + 2])
        lengths, probs = gemma_lengths() if "--gemma" in sys.argv else (tuple(range(2, 9)), None)
        widths = range(w0, w1 + 1)
        r_direct, d, gap = mixture_direct(widths, lengths, probs)
        r_sum = sum(single(w, lengths, probs)[0] for w in widths)
        print(f"mixture over widths {w0}-{w1}, token lengths {lengths[0]}-{lengths[-1]}: {d:,} HMM states, Hankel rank "
              f"{r_direct:,} (direct; next singular value / last kept {gap:.1e}), sum of single-width ranks {r_sum:,}")
        sys.exit(0 if r_direct == r_sum else 1)
    rows = []
    for w, lengths in ((3, (1, 2)), (20, (1, 2, 3)), (150, tuple(range(2, 9)))):
        r, d, gap = single(w, lengths)
        rows.append((str(w), ", ".join(map(str, lengths)) if len(lengths) < 4 else "2-8", d, r, gap))
    for w0, w1 in ((20, 150), (20, 240)):
        res = [single(w, tuple(range(2, 9))) for w in range(w0, w1 + 1)]
        rows.append((f"{w0}-{w1}", "2-8", sum(x[1] for x in res), sum(x[0] for x in res), max(x[2] for x in res)))
    lengths, probs = gemma_lengths()
    res = [single(w, lengths, probs) for w in range(20, 151)]
    rows.append(("20-150", "1-15 (Gemma)", sum(x[1] for x in res), sum(x[0] for x in res), max(x[2] for x in res)))
    print(f"{'width':>8s} {'token lengths':>14s} {'HMM states':>11s} {'Hankel rank':>12s}   largest singular value ratio past the rank")
    for wd, ln, d, r, gap in rows:
        print(f"{wd:>8s} {ln:>14s} {d:>11,} {r:>12,}   {gap:.1e}")
