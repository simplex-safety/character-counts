# predictive_geometry.py — how the (t, L, U) chart relates to prediction space.
#
# Exact tools on top of mss_core.LinewrapMSS. Everything here covers futures of
# ALL lengths (no horizon truncation) unless a horizon k is an explicit input.
#
#   backward_span(mss)        orthonormal basis of span{T_f 1 : all futures f},
#                             built by Krylov closure on the unifilar MSS
#                             generator. Two states induce the same distribution
#                             over all infinite futures iff their indicator
#                             difference is orthogonal to this span — i.e. iff
#                             their span coordinates (columns of the basis)
#                             coincide.
#   equivalence_census(mss)   partition of the enumerated states into
#                             predictive-equivalence classes, plus a kind for
#                             every nontrivial pair:
#                               'merge'  distinct underlying beliefs, identical
#                                        futures (the doomed-zone gluing;
#                                        normal mode)
#                               'alias'  literally the same belief wearing two
#                                        register labels (pending mode: the
#                                        generator's buffers do not remember the
#                                        wrap position, so all-overflow pending
#                                        states with different t coincide)
#   doomed_seed_pairs(mss)    the analytic rule: same-(L, U) states, both with
#                             t > U - c_min, merge (both modes; needs
#                             U - L <= c_min - 2 to be nonempty). Verified
#                             complete for DENSE token-length sets; for gappy
#                             sets (e.g. tok (3,4)) merges also propagate
#                             backward through predecessors, so the rule is a
#                             seed / lower bound there.
#   tv_ladder(mss, ks)        exact total-variation distance between the JOINT
#                             distributions over length-k futures, for every
#                             state pair, at each k. Monotone nondecreasing in
#                             k; its k->inf zero set is exactly the census.
#   kernel_ladder(mss, ks)    collision-kernel cosine dissimilarity via the
#                             recursion G_k = sum_x T_x G_{k-1} T_x^T. Cheap at
#                             any horizon, but Renyi-2 weighting makes it
#                             non-monotone at large k (low-collision-entropy
#                             widths dominate the kernel); use tv_ladder when
#                             the limit matters.
#
# Verified facts reproduced by the self-test (uv run --project linewrap_theory python
# predictive_geometry.py):
#
#   * tok (2,3), widths 5..9:  N = 93, backward-span dim = 35 = sum_w w,
#     census = 10 nontrivial pairs: 5 'merge' (t = w-1 vs w at known width) +
#     5 'alias' (their pending shadows); doomed_seed_pairs matches exactly.
#   * tok (1,2), widths 5..9:  census empty (a length-1 token is the finest
#     ruler tick: nothing merges).
#   * tok (3,4), widths 7..10 (gappy): census strictly contains the seed rule
#     (backward propagation, e.g. t = 3 vs 4 at known width 8).
#   * TV ladder: zero at every k on merged pairs; monotone in k; the showcase
#     pair (2,5,5) vs (2,6,6) has TV_1 = 0 (identical next-token predictions)
#     yet TV_k -> 1 (mutually singular futures).

import numpy as np
from itertools import combinations
from scipy.spatial.distance import pdist

from mss_core import LinewrapMSS, MssConfig  # noqa: F401  (re-exported for callers)


# --------------------------------------------------------------------------
# infinite-horizon machinery
# --------------------------------------------------------------------------


def backward_span(mss: LinewrapMSS, tol=1e-10, ops=None, seeds=None):
    """Orthonormal rows spanning {T_f 1 : all finite futures f} in R^N.

    Krylov closure: seed with the ones vector, push through every symbol
    operator, keep new directions, stop when a full round adds nothing —
    the stall proves futures of every length are covered.

    `ops` overrides the symbol operators — e.g. [mss.Ttok, mss.Tx[mss.NL]]
    computes the span of the LUMPED (token vs newline) pattern process, whose
    equivalence classes are "states with identical newline-placement futures"
    (a coarsening of full predictive equivalence, since the pattern is a
    function of the future).

    `seeds` overrides the seed vectors (default: the ones vector). For
    MARGINAL (forecast-card) equivalence, the functionals are Tn^h (T_x 1):
    pass ops=[mss.Tn] and seeds=[ones] + [T_x @ ones for the symbols kept].
    """
    N = mss.N
    OPS = mss.Tx if ops is None else ops
    basis = []

    def add(v):
        r = v.copy()
        for b in basis:
            r -= (r @ b) * b
        for b in basis:            # second pass for numerical stability
            r -= (r @ b) * b
        nr = np.linalg.norm(r)
        if nr > tol * max(np.linalg.norm(v), 1e-300):
            basis.append(r / nr)
            return True
        return False

    frontier = []
    for s in ([np.ones(N)] if seeds is None else list(seeds)):
        if add(s):
            frontier.append(s)
    while frontier:
        nxt = []
        for u in frontier:
            for Tx in OPS:
                v = Tx @ u
                if np.linalg.norm(v) > 1e-300 and add(v):
                    nxt.append(v)
        frontier = nxt
    return np.array(basis)


def truth_belief_key(mss: LinewrapMSS, state, decimals=12):
    """Hashable exact belief over the truth chain's states.

    Normal (t, L, U): tau-weights on (w, position t) for surviving w.
    Pending (t, L, U): tau(w) * p_k on (w, buffer k) where token k overflows.
    Two register states are the SAME belief (an alias) iff these agree.
    """
    t, lo, hi, pend = state
    ws = [w for w in range(lo, hi + 1)
          if mss.pi_w[w - mss.cfg.w0] > 0]
    items = []
    if not pend:
        for w in ws:
            items.append((w, "S", t, mss.pi_w[w - mss.cfg.w0]))
    else:
        for w in ws:
            for k in range(mss.n):
                if t + int(mss.tok[k]) > w:
                    items.append((w, "B", k, mss.pi_w[w - mss.cfg.w0] * mss.p[k]))
    z = sum(x[-1] for x in items)
    return tuple((w, kind, j, round(v / z, decimals)) for w, kind, j, v in items)


def equivalence_census(mss: LinewrapMSS, tol=1e-9, span=None):
    """Group states by identical infinite-future distributions.

    Returns dict with:
      'classes'  list of index-tuples, only classes with >= 2 members
      'labels'   int array, labels[i] = class id (singletons included)
      'pairs'    list of (i, j, kind) over within-class pairs,
                 kind in {'merge', 'alias'}
      'span_dim' dimension of the backward span (linear rank over states)
    """
    C = backward_span(mss) if span is None else span
    coords = C.T                                  # state i -> C[:, i]
    order = np.lexsort(coords.T[::-1])
    labels = np.full(mss.N, -1, int)
    cid = 0
    labels[order[0]] = 0
    for a, b in zip(order[:-1], order[1:]):
        if np.max(np.abs(coords[a] - coords[b])) > tol:
            cid += 1
        labels[b] = cid
    classes = []
    for c in range(cid + 1):
        members = tuple(np.flatnonzero(labels == c))
        if len(members) >= 2:
            classes.append(members)
    pairs = []
    for members in classes:
        keys = {i: truth_belief_key(mss, mss.states[i]) for i in members}
        for i, j in combinations(members, 2):
            kind = "alias" if keys[i] == keys[j] else "merge"
            pairs.append((i, j, kind))
    return {"classes": classes, "labels": labels, "pairs": pairs,
            "span_dim": C.shape[0]}


def doomed_seed_pairs(mss: LinewrapMSS):
    """Analytic merge rule: same (L, U), same mode, both t > U - c_min.

    Complete for dense token-length sets (self-test); a strict subset for
    gappy sets, where the ε-machine also merges predecessors.
    """
    cmin = int(mss.tok.min())
    groups = {}
    for i, (t, lo, hi, pend) in enumerate(mss.states):
        if t > hi - cmin:
            groups.setdefault((lo, hi, pend), []).append(i)
    out = set()
    for members in groups.values():
        for i, j in combinations(sorted(members), 2):
            out.add((i, j))
    return out


# --------------------------------------------------------------------------
# horizon ladders
# --------------------------------------------------------------------------


def tv_ladder(mss: LinewrapMSS, ks, dtype=np.float64, block=2048, rows=None,
              ops=None):
    """Exact pairwise TV between joint length-k future distributions.

    Returns {k: condensed distance vector} in itertools.combinations order
    (i < j). Column sweep: u_f = T_{x1} (... (T_{xk} 1)); L1 accumulated in
    blocks so memory stays O(N * block). `rows` restricts the PAIRS to a
    subset of states (the sweep itself is always global, so the distances
    are exact regardless). `ops` overrides the symbol operators — e.g.
    [mss.Ttok, mss.Tx[mss.NL]] measures the lumped newline-pattern process
    (2-symbol alphabet, so far deeper horizons are affordable).
    """
    ks = sorted(set(int(k) for k in ks))
    OPS = mss.Tx if ops is None else ops
    N, A = mss.N, len(OPS)
    take = np.arange(N) if rows is None else np.asarray(rows)
    n_pairs = len(take) * (len(take) - 1) // 2
    acc = {k: np.zeros(n_pairs, dtype) for k in ks}
    kmax = max(ks)

    buf = {k: [] for k in ks}

    def flush(k):
        if not buf[k]:
            return
        M = np.stack(buf[k], axis=1)              # (len(take), B)
        # pairwise L1 over this block of columns (pdist matches
        # itertools.combinations order), added into the accumulator
        acc[k] += pdist(M, "cityblock")
        buf[k].clear()

    def rec(u, depth):
        for x in range(A):
            ux = OPS[x] @ u
            if depth in acc:
                buf[depth].append(ux[take])
                if len(buf[depth]) >= block:
                    flush(depth)
            if depth < kmax and ux.max() > 0:
                rec(ux, depth + 1)

    rec(np.ones(N), 1)
    for k in ks:
        flush(k)
    return {k: 0.5 * acc[k] for k in ks}


def kernel_ladder(mss: LinewrapMSS, ks):
    """Collision-kernel cosine dissimilarity 1 - cos_k for every pair,
    via G_k = sum_x T_x G_{k-1} T_x^T (renormalized each step; cosine is
    scale-invariant). Cheap at any k; NOT monotone at large k (Renyi-2
    reweighting toward low-collision-entropy widths) — see module docstring.
    Returns {k: condensed vector} in combinations order.
    """
    ks = sorted(set(int(k) for k in ks))
    N = mss.N
    iu = np.triu_indices(N, k=1)
    out = {}
    G = np.ones((N, N))
    step = 0
    for k in ks:
        while step < k:
            G = sum((Tx @ (Tx @ G.T).T for Tx in mss.Tx),
                    np.zeros_like(G))
            G /= G.max()
            step += 1
        d = np.sqrt(np.clip(np.diag(G), 1e-300, None))
        cos = np.clip(G / np.outer(d, d), 0.0, 1.0)
        out[k] = (1.0 - cos)[iu]
    return out


def pair_pos(N, i, j):
    """Index of (i < j) in the condensed combinations order."""
    if i > j:
        i, j = j, i
    return i * (2 * N - i - 3) // 2 + j - 1


# --------------------------------------------------------------------------
# self-test: the verified facts
# --------------------------------------------------------------------------

if __name__ == "__main__":
    def census_pairs(cfg):
        m = LinewrapMSS(cfg)
        c = equivalence_census(m)
        return m, c

    # 1. tok (2,3): doomed gluing on the diagonal sheets, and nothing else.
    m, c = census_pairs(MssConfig(w0=5, w1=9, tok=(2, 3)))
    kinds = sorted((mss_kind for *_, mss_kind in c["pairs"]))
    assert m.N == 93 and c["span_dim"] == 35, (m.N, c["span_dim"])
    assert kinds == ["alias"] * 5 + ["merge"] * 5, kinds
    assert {(i, j) for i, j, _ in c["pairs"]} == doomed_seed_pairs(m)
    for i, j, kind in c["pairs"]:
        si, sj = m.states[i], m.states[j]
        assert si[1:3] == sj[1:3] and si[3] == sj[3]
    print("tok (2,3) w 5..9 : N=93 span=35  5 merges + 5 aliases, "
          "= analytic rule  OK")

    # 2. tok (1,2): a length-1 token is the finest ruler tick — no gluing.
    m, c = census_pairs(MssConfig(w0=5, w1=9, tok=(1, 2)))
    assert c["pairs"] == [] and doomed_seed_pairs(m) == set()
    print("tok (1,2) w 5..9 : census empty  OK")

    # 3. gappy tok (3,4): merges propagate backward past the seed rule.
    m, c = census_pairs(MssConfig(w0=7, w1=10, tok=(3, 4)))
    got = {(i, j) for i, j, _ in c["pairs"]}
    seed = doomed_seed_pairs(m)
    assert seed < got, (len(seed), len(got))
    prop = [(m.states[i], m.states[j]) for i, j in sorted(got - seed)]
    assert (m.idx[(3, 8, 8, False)], m.idx[(4, 8, 8, False)]) in got
    print(f"tok (3,4) w 7..10: census {len(got)} pairs > seed {len(seed)} "
          f"(backward propagation, e.g. {prop[0][0]} == {prop[0][1]})  OK")

    # 4. TV ladder: zero on merged pairs at every k, monotone, and the
    #    showcase pair — identical next-token laws, singular futures.
    m, c = census_pairs(MssConfig(w0=5, w1=9, tok=(2, 3)))
    ks = [1, 2, 4, 6, 8]
    tv = tv_ladder(m, ks)
    for i, j, _ in c["pairs"]:
        for k in ks:
            assert tv[k][pair_pos(m.N, i, j)] < 1e-12
    a = m.idx[(2, 5, 5, False)]
    b = m.idx[(2, 6, 6, False)]
    tr = [tv[k][pair_pos(m.N, a, b)] for k in ks]
    assert tr[0] < 1e-12 and all(x <= y + 1e-12 for x, y in zip(tr, tr[1:]))
    assert tr[-1] > 0.6
    rng = np.random.default_rng(0)
    for _ in range(200):
        i, j = rng.choice(m.N, 2, replace=False)
        seq = [tv[k][pair_pos(m.N, min(i, j), max(i, j))] for k in ks]
        assert all(x <= y + 1e-9 for x, y in zip(seq, seq[1:]))
    print(f"TV ladder        : 0 on all census pairs; monotone; showcase "
          f"(2,5,5)v(2,6,6): {['%.3f' % x for x in tr]}  OK")

    # 5. kernel ladder: zero on merged pairs (any k).
    kd = kernel_ladder(m, [1, 8])
    for i, j, _ in c["pairs"]:
        assert kd[8][pair_pos(m.N, i, j)] < 1e-9
    print("kernel ladder    : 0 on census pairs  OK")

    print("all predictive_geometry self-tests passed")
