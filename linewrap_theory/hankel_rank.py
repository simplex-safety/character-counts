# The table of the appendix "Minimal linear dimension of the line-wrap process": the number of states of
# the explicit line-wrap HMM and the rank of its Hankel matrix (the minimal dimension of any linear model of
# the process), for single widths and for mixtures over widths.
#
# The HMM for one width w and token lengths c_1..c_n (each drawn with probability 1/n) is the one written out
# in the appendix: w + 1 position states S_0..S_w and n buffer states B_0..B_{n-1}. From S_i a token k that
# fits (i + c_k <= w) is emitted and moves to S_{i + c_k}; one that does not fit emits a newline and moves to
# B_k, which then emits token k and moves to S_{c_k}. Documents start from the machine's stationary
# distribution, as in the process the toys are trained on (training/matrices.py, linewrap), so S_0, which
# only a document's very first token could leave, is never reached.
#
# The Hankel matrix H[h, f] = P(h f) factors through the states, H = F B with F the reachable row vectors
# eta_0 T_h and B the observable column vectors T_f 1, so its rank is the rank of F_basis @ B_basis, where the
# two bases span the reachable and observable subspaces (Krylov closure under the token operators). The rank of
# a mixture over widths is taken as the sum of the single-width ranks; --check-mixture W0 W1 computes a small
# mixture's rank directly, as one block-diagonal machine, and compares it with the sum (for widths 20-40 both
# are 735).
#
# Usage (from the repo root):
#   uv run --project linewrap_theory linewrap_theory/hankel_rank.py
#   uv run --project linewrap_theory linewrap_theory/hankel_rank.py --check-mixture 20 40
# CPU only. Takes about a minute (most of it the widths up to 240).

import sys

import numpy as np


def linewrap_hmm(w, lengths):
    """token-conditioned operators {symbol: (d x d) matrix} and the initial row vector of the width-w machine;
    symbols are the token indices 0..n-1 and "NL" (the newline)"""
    n = len(lengths); d = w + 1 + n; p = 1.0 / n
    S = lambda i: i                     # noqa: E731  position states
    Bk = lambda k: w + 1 + k            # noqa: E731  buffer states
    T = {k: np.zeros((d, d)) for k in range(n)}; T["NL"] = np.zeros((d, d))
    for i in range(w + 1):
        for k, ck in enumerate(lengths):
            if i + ck <= w:
                T[k][S(i), S(i + ck)] += p
            else:
                T["NL"][S(i), Bk(k)] += p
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


def single(w, lengths):
    T, eta = linewrap_hmm(w, lengths)
    return hankel_rank(T, eta)


def mixture_direct(widths, lengths):
    """the mixture over widths as one block-diagonal machine (uniform prior over widths)"""
    blocks = [linewrap_hmm(w, lengths) for w in widths]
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
        lengths = tuple(range(2, 9)); widths = range(w0, w1 + 1)
        r_direct, d, gap = mixture_direct(widths, lengths)
        r_sum = sum(single(w, lengths)[0] for w in widths)
        print(f"mixture of linewrap(w, (2,...,8)) over w = {w0}..{w1}: {d:,} HMM states, Hankel rank {r_direct:,} "
              f"(direct; next singular value / last kept {gap:.1e}), sum of single-width ranks {r_sum:,}")
        sys.exit(0 if r_direct == r_sum else 1)
    rows = []
    for w, lengths in ((3, (1, 2)), (20, (1, 2, 3)), (150, tuple(range(2, 9)))):
        r, d, gap = single(w, lengths)
        rows.append((f"linewrap({w}, ({','.join(map(str, lengths)) if len(lengths) < 4 else '2,...,8'}))", d, r, gap))
    for w0, w1 in ((20, 150), (20, 240)):
        lengths = tuple(range(2, 9)); res = [single(w, lengths) for w in range(w0, w1 + 1)]
        rows.append((f"mixture of linewrap(w, (2,...,8)) over w = {w0}..{w1}", sum(x[1] for x in res), sum(x[0] for x in res),
                     max(x[2] for x in res)))
    print(f"{'process':55s} {'HMM states':>11s} {'Hankel rank':>12s}   largest singular value ratio past the rank")
    for name, d, r, gap in rows:
        print(f"{name:55s} {d:>11,} {r:>12,}   {gap:.1e}")
