"""Line-wrap generator matrix functions (exact HMM + GHMM clock + coarse-grained HMM).

Registers `linewrap` (exact line-wrap HMM), `linewrap_clock` (rank-3 soft GHMM approximation),
and `linewrap_coarse` (k-stage coarse-graining of the exact chain) into simplexity's
matrix-function registries on import.
See predicted_geometry/linewrap_generators.md for the full derivation (predicted_geometry/linewrap_clock.md is a
terse operator cheat-sheet).
"""
import numpy as np
import jax.numpy as jnp
from jax import Array


def jax_x64_enabled():
    """True when jax_enable_x64 is on, so the numpy fast path matches jnp.zeros' dtype."""
    import jax
    return bool(jax.config.jax_enable_x64)

from simplexity.generative_processes.transition_matrices import GHMM_MATRIX_FUNCTIONS, HMM_MATRIX_FUNCTIONS


def normalize_token_weights(token_weights, n_tok):
    """Resolve an optional per-char-token pmf to a length-`n_tok` list of probabilities.

    None -> exactly uniform (the literal float 1.0/n_tok per entry), so every pre-existing
    caller/config produces bit-identical numbers. Otherwise the given weights are validated
    (right length, non-negative, positive sum) and normalized to sum to 1.
    """
    if token_weights is None:
        return [1.0 / n_tok] * n_tok
    w = [float(x) for x in token_weights]
    if len(w) != n_tok:
        raise ValueError(f"token_weights has length {len(w)}, expected n_tok={n_tok}")
    if any(x < 0 for x in w):
        raise ValueError(f"token_weights must be non-negative, got {w}")
    tot = sum(w)
    if tot <= 0:
        raise ValueError("token_weights must sum to a positive number")
    return [x / tot for x in w]


def linewrap(w_max: int = 8, token_chars=(1, 2, 3), token_weights=None) -> Array:
    """Line-wrap process: each char-token represents a fixed number of characters.

    `token_chars[k]` = number of characters token k represents. States S_0..S_{w_max}
    encode "i chars into the current line". From S_i the intended emission k occurs with
    prob 1/n_tok; if i + token_chars[k] <= w_max the chain emits k and moves to
    S_{i+token_chars[k]}, else it emits the newline token and parks in buffer state B_k.
    From B_k the chain deterministically emits k and advances to S_{token_chars[k]}, so the
    wrapped token's char-count is preserved.

    Vocab = n_tok + 1 (char tokens 0..n_tok-1 plus newline = token n_tok). Total states =
    w_max + 1 + n_tok (S_0..S_{w_max} plus one buffer per char token). S_0 is unreachable
    under the stationary/buffer start; kept for index clarity.

    Defaults (1,2,3) reproduce the original 1/2/3-char, vocab-4 process.

    `token_weights` generalizes the candidate draw from uniform to an arbitrary pmf over the
    char tokens: candidate k is intended with probability p_k = token_weights[k] (normalized)
    instead of 1/n_tok. Everything else -- the fit/overflow rule, the buffer mechanics, the
    vocab layout -- is unchanged, and token_weights=None reproduces the uniform matrices
    exactly (p_k is then the literal float 1.0/n_tok).

    Args:
        w_max: line width. Must be >= max(token_chars) so the largest token fits a fresh line.
        token_chars: per-token character counts.
        token_weights: optional per-token selection probabilities (any positive scale; they are
            normalized). None (default) = uniform 1/len(token_chars) each.
    """
    token_chars = tuple(int(c) for c in token_chars)
    n_tok = len(token_chars)
    if w_max < max(token_chars):
        raise ValueError(f"linewrap requires w_max >= max(token_chars)={max(token_chars)}, got {w_max}")

    n_mid = w_max + 1              # S_0..S_{w_max}
    n_states = n_mid + n_tok       # + one buffer B_k per char token
    NL = n_tok                     # newline token id
    probs = normalize_token_weights(token_weights, n_tok)

    # Filled in numpy and converted once, rather than ~w_max*n_tok functional jnp `.at[].set()`
    # updates each of which materializes a whole new (n_tok+1, n_states, n_states) array. Same
    # dtype as jnp.zeros would have produced and the same scalars written into the same cells, so
    # the result is bitwise what the jnp version returned -- but building the 131-component
    # w20-150 mixture drops from minutes to well under a second.
    dtype = np.dtype(jnp.zeros((), jnp.float32).dtype if not jax_x64_enabled() else jnp.float64)
    T = np.zeros((n_tok + 1, n_states, n_states), dtype=dtype)

    # Mid-line: from S_i, intended token k -> advance by token_chars[k] or wrap.
    for i in range(n_mid):
        for k in range(n_tok):
            p = probs[k]
            dest = i + token_chars[k]
            if dest <= w_max:
                T[k, i, dest] = p
            else:
                T[NL, i, n_mid + k] += p

    # Buffer states: deterministically emit the deferred token, land token_chars[k] in.
    for k in range(n_tok):
        T[k, n_mid + k, token_chars[k]] = 1.0

    return jnp.asarray(T)


HMM_MATRIX_FUNCTIONS["linewrap"] = linewrap


def linewrap_clock(L: float | None = None, K: float = 1.5, token_chars=(1, 2, 3), *,
                   w: float | None = None, alpha: float | None = None,
                   g: float | None = None, beta: float | None = None, weights=None) -> Array:
    """3-state GHMM "clock": a compact rank-3 approximation of `linewrap` (arbitrary vocab).

    State is (mass, mass*amp*cos(phi), mass*amp*sin(phi)): coordinate 0 is the conserved
    probability mass; coords 1-2 are a damped rotation -- a clock hand tracking position within
    the line. Each char-token k advances the phase by token_chars[k]*alpha and damps the
    amplitude by g**token_chars[k]; the newline gate is

        P(newline | phi) = (sum_k b_k) * (1 - amp*cos(phi))          b_k = beta*token_chars[k]

    a single raised cosine (soft wrap), and the newline operator resets the phase to 0 (fresh
    line). Vocab = len(token_chars) char-tokens + 1 newline, identical to `linewrap`, but only
    3 states regardless of line width -- a *soft* approximation (gentle ramp, not the exact
    step; full discussion in predicted_geometry/linewrap_generators.md).

    Returned in simplexity's [symbol, from, to] convention (the column operators T_x[to,from]
    transposed). The net operator sum_x T[x] has principal eigenvalue 1 with right eigenvector
    (1,0,0) -- the normalizer the GHMM picks up automatically.

    Two physical knobs set everything; pass alpha/g/beta to override the derived geometry.

        L -- target mean line length (chars), the scale knob.  Sets
                 alpha = pi / L          (the wrap rides at phase pi, ~L chars in)
                 beta  = 1 / (n * L)     (per-char newline hazard n*beta = 1/L  ->  mean line ~ L)
             beta = 1/(n*L) pins the mean to ~L for ANY n.  (This is the honest form of the old
             edge_C/w: edge_C ~ 0.34 was just 1/n for the default n=3, so hard-coding it made
             e.g. single-token lines ~3x too long.)
        K -- softness / validity margin (default 1.5), the shape knob.  Sets
                 g = 1 - K / L           (= 1 - K*n*beta)
             so amp@wrap = g**L -> e**(-K): K is exactly -ln(amp surviving to the wrap).  Valid
             iff K >= K_edge, with K_edge ~ 1 for fine tokens rising to ~1 + c_max/L for coarse
             ones; K=1.5 is safely valid across normal (n, L).  Smaller K = sharper but nearer
             the edge -- for the exact sharpest-valid g use linewrap_clock_edge_g (an exact DP).

    Args:
        L: mean line length (chars); primary scale knob.  Defaults to `w` if given, else 10.
        K: softness factor; g = 1 - K/L.  Default 1.5 (safe).  Lower = sharper / nearer the edge.
        token_chars: per-token character counts (token k emits token_chars[k] chars).
        w: back-compat alias for L.
        alpha, g, beta: explicit overrides for the L/K-derived geometry (advanced).
        weights: per-token selection probabilities p_k (default uniform 1/n_tok).
    """
    import math

    chars = [int(x) for x in token_chars]
    n = len(chars)

    # Two-knob calibration (see docstring); explicit alpha/g/beta override.
    if L is None:
        L = float(w) if w is not None else 10.0   # mean line length; `w` is a back-compat alias
    if alpha is None:
        alpha = math.pi / float(L)
    if beta is None:
        beta = 1.0 / (n * float(L))               # per-char hazard n*beta = 1/L -> mean line ~ L (any n)
    if g is None:
        g = 1.0 - K * float(beta) * n             # = 1 - K/L ; amp@wrap ~ e**(-K)

    if weights is None:
        p = [1.0 / n] * n
    else:
        tot = float(sum(weights))
        p = [float(wt) / tot for wt in weights]
    b = [beta * ck for ck in chars]
    B = sum(b)

    mats = []
    for k, ck in enumerate(chars):
        gk = p[k] * g ** ck
        cos, sin = math.cos(ck * alpha), math.sin(ck * alpha)
        # column operator T_k[to, from]; simplexity expects [from, to] -> transpose
        col = jnp.array([[p[k] - b[k], b[k],      0.0],
                         [0.0,         gk * cos, -gk * sin],
                         [0.0,         gk * sin,  gk * cos]])
        mats.append(col.T)
    col_nl = jnp.array([[B, -B, 0.0],
                        [B, -B, 0.0],
                        [0.0, 0.0, 0.0]])
    mats.append(col_nl.T)
    return jnp.stack(mats, axis=0)


GHMM_MATRIX_FUNCTIONS["linewrap_clock"] = linewrap_clock


def linewrap_clock_valid(token_chars, alpha, beta, g, weights=None, max_chars=20000,
                         tol=1e-11) -> bool:
    """Exact validity test for `linewrap_clock`: True iff every word probability is >= 0.

    Decidable (a proof, not a sampled estimate) because the phase is pinned by the character
    count (phi = m*alpha), the per-token amplitude update is monotone in the amplitude, and the
    amplitude contracts for g < 1.  So the worst case at each char-count m is the *maximum*
    reachable amplitude, tracked by a 1-D dynamic program; the clock is valid iff no m drives
    any emission probability out of [0, 1].  (Verified against brute-force enumeration of all
    token sequences.)
    """
    import math
    chars = [int(x) for x in token_chars]
    n = len(chars)
    if weights is None:
        p = [1.0 / n] * n
    else:
        tot = float(sum(weights))
        p = [float(wt) / tot for wt in weights]
    b = [beta * ck for ck in chars]
    B = sum(b)
    amp_max = {0: 1.0}
    horizon = 2 * int(math.pi / alpha) + 2
    for m in range(max_chars):
        amp = amp_max.get(m)
        if amp is None:
            continue
        cs = math.cos(m * alpha)
        p_nl = B * (1.0 - amp * cs)
        if p_nl < -tol or p_nl > 1.0 + tol:
            return False
        for ck, bk, pk in zip(chars, b, p):
            p_tok = pk - bk * (1.0 - amp * cs)
            if p_tok < -tol:
                return False
            if p_tok > 0.0:
                nxt = pk * g ** ck * amp / p_tok
                if nxt > amp_max.get(m + ck, 0.0):
                    amp_max[m + ck] = nxt
        if amp < 1e-9 and m > horizon:
            break
    return True


def linewrap_clock_edge_g(token_chars, alpha, beta, weights=None, iters=48) -> float:
    """Largest g for which `linewrap_clock` stays valid (the sharpest valid clock at this
    alpha/beta), by bisecting `linewrap_clock_valid`."""
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if linewrap_clock_valid(token_chars, alpha, beta, mid, weights=weights):
            lo = mid
        else:
            hi = mid
    return lo


def linewrap_coarse(w: int, k: int, token_chars=(1, 2, 3)) -> Array:
    """k-stage coarse-graining of the exact `linewrap` HMM -- a faithful few-state stand-in.

    Lumps `linewrap(w)`'s w+1 position states S_0..S_w into `k` contiguous stage-buckets (the
    O(w) blow-up) while keeping the n buffer states B_k intact (they are O(n), independent of w,
    and carry the overflowed token so its chars open the next line). Result: k + n states, a plain
    *nonnegative* HMM (no GHMM nonnegativity fight, unlike `linewrap_clock`).

    The lumping is the standard projection of the exact chain under the uniform within-bucket
    occupancy approximation: with A the position->bucket aggregation (one-hot) and W the uniform
    within-bucket averaging (W[a,i] = 1/|G_a| for i in bucket a), every per-symbol operator is

        T_coarse[x] = W @ T[x] @ A

    which keeps rows summing to 1 and all entries >= 0. Concretely a token of c chars advances to
    the next stage with probability ~ c/m (m = bucket width), can jump several stages when c > m,
    and the newline is entered into buffer B_k from a stage with probability ~ p_k * c_k / m --
    token- and position-dependent, exactly the exact chain's mechanism, just bucketed. From B_k the
    chain deterministically re-emits token k into the first stage, preserving the carry-over. See
    predicted_geometry/linewrap_generators.md section 5. Recovers `linewrap` exactly when k = w + 1 (one position
    per stage).

    Vocab = len(token_chars) + 1 (char tokens + newline), identical to `linewrap`. Returned in
    [symbol, from, to] form; new states are the k stages (0..k-1) then the n buffers (k..k+n-1).
    The fresh-line start is uniform over the n buffers (as in `build_linewrap_nonergodic`).

    Args:
        w: line width (max chars), as in `linewrap`'s w_max.
        k: number of stage-buckets, 1 <= k <= w + 1. Larger k -> sharper wrap and more states;
            k = w + 1 is the exact chain.
        token_chars: per-token character counts (uniform selection, as in `linewrap`).
    """
    import numpy as np

    chars = tuple(int(c) for c in token_chars)
    n = len(chars)
    if not (1 <= k <= w + 1):
        raise ValueError(f"linewrap_coarse needs 1 <= k <= w+1 ({w + 1}), got k={k}")

    T = np.asarray(linewrap(w, token_chars=chars))   # [symbol, from, to], states S_0..S_w then B_k
    n_pos = w + 1                                     # position states
    n_old = n_pos + n                                 # + n buffers (the last n states)
    n_new = k + n

    # group map: positions -> k contiguous buckets; each buffer kept as its own lumped state
    grp = np.empty(n_old, dtype=int)
    for b, idxs in enumerate(np.array_split(np.arange(n_pos), k)):
        grp[idxs] = b
    grp[n_pos:] = k + np.arange(n)

    A = np.zeros((n_old, n_new))                      # A[old, new] one-hot bucket membership
    A[np.arange(n_old), grp] = 1.0
    W = (A / A.sum(axis=0)).T                         # W[new, old] = 1/|bucket| (uniform occupancy)

    T_coarse = np.einsum("ai,xij,jb->xab", W, T, A)   # = W @ T[x] @ A per symbol
    return jnp.asarray(T_coarse)


HMM_MATRIX_FUNCTIONS["linewrap_coarse"] = linewrap_coarse


def build_linewrap_nonergodic(w_maxes, component_weights, token_chars=(1, 2, 3), device=None,
                              token_weights=None):
    """Nonergodic mixture of linewrap components, one per line-width.

    Each component starts with uniform belief over its n_tok buffer states (fresh-line
    start). Shared vocab {0..n_tok}. Used for ad-hoc/offline construction; training configs
    instead use the idiomatic build_nonergodic_process_from_spec with process_name=linewrap.

    Args:
        w_maxes: per-component line widths.
        component_weights: mixture weights (will be normalized).
        token_chars: per-token character counts (shared across components).
        device: device placement passed through to component HMMs.
        token_weights: optional per-char-token selection pmf (None = uniform). The fresh-line
            buffer start is weighted the same way, so the first emitted token follows the pmf.
    """
    from simplexity.generative_processes.hidden_markov_model import HiddenMarkovModel
    from simplexity.generative_processes.nonergodic_generative_process import NonErgodicGenerativeProcess

    n_tok = len(token_chars)
    probs = normalize_token_weights(token_weights, n_tok)
    components = []
    for w_max in w_maxes:
        T = linewrap(int(w_max), token_chars=token_chars, token_weights=token_weights)
        n_states = T.shape[1]
        initial_state = jnp.zeros(n_states).at[n_states - n_tok:].set(jnp.asarray(probs))
        components.append(HiddenMarkovModel(T, initial_state=initial_state, device=device))

    vocab_maps = [list(range(n_tok + 1))] * len(components)
    return NonErgodicGenerativeProcess(
        components=components,
        component_weights=component_weights,
        vocab_maps=vocab_maps,
        device=device,
    )
