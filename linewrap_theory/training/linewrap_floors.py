"""Exact optimal-loss floors for the fixed-width nonergodic line-wrap process.

The mixture is "pick a line width w from a prior, then run linewrap(w) forever". Two floors
matter, and they bracket what a model can possibly do:

    floor_w      CLAIRVOYANT: the observer is told the realized width w. This is the entropy of
                 the emission rule itself and is a lower bound for anything, on any eval split.
    floor_bayes  BAYES: the observer knows only the PRIOR over widths and must infer w from the
                 prefix. This is the true optimum for the training distribution, so on an
                 in-distribution eval batch  floor_w <= floor_bayes <= CE_model,  and
                 CE_model - floor_bayes -> 0 iff the model is optimal.

Why it is exact rather than Monte-Carlo over a belief tensor: the char tokens are in bijection
with character counts, so the fill (chars into the current line) is known EXACTLY from the token
prefix alone -- reset to 0 at a newline, then set by the deferred token's own count. The only
latent variable is w, it lives on a finite grid, and the one-step predictive probability given w
has a closed form:

    ordinary position, fill t:   P(char k) = p_k * [t + c_k <= w]
                                 P(newline) = sum_k p_k * [t + c_k > w]
    deferred slot (the position right after a newline that overflowed at fill t_w):
                                 P(parked = k) = p_k * [t_w + c_k > w] / sum_m p_m [t_w + c_m > w]

with p_k the per-char-token selection pmf (uniform 1/n_tok by default, the measured gemma
token-length distribution for the "empirical" variant). The Bayes mixture is then a finite sum
and the whole sequence is one cumsum rather than a Python loop over positions:

    A_t(w) = log prior(w) + sum_{s<t} log q_s(w)
    Z_t    = logsumexp_w A_t(w)
    -log p_bayes(token_t) = -(Z_{t+1} - Z_t)

Widths that are inconsistent with the prefix get q = 0 and drop out of the posterior on their own,
which is exactly the (c, L, U) interval-belief story in scratchpads/interval_averaging/ -- here
carried out in closed form instead of being probed.

Everything is numpy float64 and costs O(B * T * |w_grid|); at B=256, T=511, |w|=131 that is a
few hundred MB of transient, so `chunk` batches it.
"""
from __future__ import annotations

import numpy as np

TINY = 1e-300


def _prep(toks, char_in, token_chars):
    """Shared per-position quantities: fill before each step, deferred mask, overflow fill."""
    toks = np.asarray(toks, dtype=np.int64)
    char_in = np.asarray(char_in, dtype=np.int64)
    B, T = toks.shape
    n_tok = len(token_chars)
    NL = n_tok
    # fill BEFORE each step: 0 at t=0 (fresh line), else char_in[t-1] (0 right after a newline)
    pos_before = np.zeros((B, T), dtype=np.int64)
    pos_before[:, 1:] = char_in[:, :-1]
    is_nl = toks == NL
    deferred = np.zeros((B, T), dtype=bool)
    deferred[:, 1:] = is_nl[:, :-1]
    # fill at the overflow moment for a deferred slot = the fill before the preceding newline
    pos_ovf = np.zeros((B, T), dtype=np.int64)
    pos_ovf[:, 1:] = pos_before[:, :-1]
    return toks, pos_before, pos_ovf, is_nl, deferred, NL


def _miss_mass_table(w_grid, token_chars, probs):
    """(max_fill+1, W) lookup: mass of candidate tokens that do NOT fit, per (fill, width).

    This is the newline hazard. It depends on the position only through the fill, and the fill is
    bounded by the largest width, so the whole (B, T, W, K) tensor collapses to a tiny table.
    It is summed DIRECTLY over the non-fitting tokens rather than as 1 - (fitting mass): with a
    non-uniform pmf the latter rounds to a small NEGATIVE number when every token fits, and
    log() of that is NaN.
    """
    max_fill = int(np.max(w_grid))
    fills = np.arange(max_fill + 1, dtype=np.int64)
    fits = fills[:, None, None] + np.asarray(token_chars)[None, None, :] <= np.asarray(w_grid)[None, :, None]
    return ((~fits) * probs[None, None, :]).sum(axis=2)       # (max_fill+1, W)


def _log_q(toks_c, pos_before_c, pos_ovf_c, is_nl_c, deferred_c, w_grid, token_chars, probs, mm,
           eps=0.0):
    """log q_t(w) for one batch chunk: (b, T, W) log one-step predictive of the realized token."""
    tc = np.asarray(token_chars, dtype=np.int64)
    w = np.asarray(w_grid, dtype=np.int64)
    n_tok = len(tc)
    top = mm.shape[0] - 1

    miss_mass = mm[np.clip(pos_before_c, 0, top)]                 # (b, T, W)  = P(newline | w)
    miss_mass_ovf = mm[np.clip(pos_ovf_c, 0, top)]                # (b, T, W)

    k = np.clip(toks_c, 0, n_tok - 1)                             # realized char token (junk at NL)
    c_k = tc[k]
    p_k = probs[k][:, :, None]                                    # (b, T, 1)
    tok_fits = (pos_before_c + c_k)[:, :, None] <= w[None, None, :]
    tok_missed_ovf = (pos_ovf_c + c_k)[:, :, None] > w[None, None, :]

    q = np.where(tok_fits, p_k, 0.0)                              # ordinary char emission
    q = np.where(is_nl_c[:, :, None], miss_mass, q)               # newline: non-fitting mass
    q_def = np.where(tok_missed_ovf, p_k, 0.0) / np.maximum(miss_mass_ovf, TINY)
    q = np.where(deferred_c[:, :, None], q_def, q)
    if eps > 0:
        q = np.maximum(q, eps)      # only for a deliberately mismatched prior (see `eps` in
    with np.errstate(divide="ignore"):   # linewrap_floors); 0 keeps the floors exact.
        return np.log(q)


def _logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def linewrap_floors(toks, char_in, width, token_chars, w_grid, token_weights=None,
                    prior=None, chunk=64, eps=0.0):
    """Exact clairvoyant and Bayes floors for a batch of fixed-width line-wrap sequences.

    Args:
        toks:        (B, T) emitted tokens; == the trainer's labels when eos_token is None.
        char_in:     (B, T) chars into the line AFTER each token (from the sampler's feats).
        width:       (B,) the realized width of each sequence (from the sampler's feats).
        token_chars: per-token character counts, length K.
        w_grid:      the widths the Bayes observer's prior is supported on (e.g. the TRAINED
                     widths -- the prior the model was actually trained under).
        token_weights: per-char-token selection pmf; None = uniform.
        prior:       prior over w_grid; None = uniform over w_grid.
        chunk:       batch rows processed at once (memory knob only; results are unaffected).
        eps:         predictive-probability clamp. Leave at 0 (exact) for any prior that actually
                     covers the data. Set to something like 1e-12 ONLY for a deliberately
                     mismatched reference agent -- e.g. the train-prior agent scored on held-out
                     widths, where the evidence can rule out every width in its prior and the
                     unclamped answer is +inf. Such a number is a reference, not a bound.

    Returns dict of floats (nats/token, averaged over batch and positions):
        floor_w      clairvoyant floor  -- valid lower bound on ANY split
        floor_bayes  Bayes-over-w_grid floor -- the true optimum when width ~ prior on w_grid
      plus the per-position means under the same names with the "_per_position" suffix.
    """
    tc = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(tc)
    if token_weights is None:
        probs = np.full(n_tok, 1.0 / n_tok, dtype=np.float64)
    else:
        probs = np.asarray([float(x) for x in token_weights], dtype=np.float64)
        if probs.shape != (n_tok,):
            raise ValueError(f"token_weights has shape {probs.shape}, expected ({n_tok},)")
        probs = probs / probs.sum()

    w_grid = np.asarray([int(x) for x in w_grid], dtype=np.int64)
    W = len(w_grid)
    with np.errstate(divide="ignore"):
        log_prior = (np.full(W, -np.log(W)) if prior is None
                     else np.log(np.asarray(prior, dtype=np.float64)
                                 / np.sum(np.asarray(prior, dtype=np.float64))))

    toks, pos_before, pos_ovf, is_nl, deferred, _ = _prep(toks, char_in, tc)
    B, T = toks.shape
    width = np.broadcast_to(np.asarray(width, dtype=np.int64).reshape(-1), (B,))

    mm = _miss_mass_table(w_grid, tc, probs)
    sum_w = np.zeros(T, dtype=np.float64)
    sum_b = np.zeros(T, dtype=np.float64)
    for lo in range(0, B, chunk):
        hi = min(lo + chunk, B)
        logq = _log_q(toks[lo:hi], pos_before[lo:hi], pos_ovf[lo:hi], is_nl[lo:hi],
                      deferred[lo:hi], w_grid, tc, probs, mm, eps)            # (b, T, W)

        # clairvoyant: pick the column of the realized width
        col = np.searchsorted(w_grid, width[lo:hi])
        col = np.clip(col, 0, W - 1)
        if not np.all(w_grid[col] == width[lo:hi]):
            missing = sorted(set(width[lo:hi][w_grid[col] != width[lo:hi]].tolist()))
            raise ValueError(f"realized widths not on w_grid: {missing[:8]}")
        logp_w = np.take_along_axis(logq, col[:, None, None], axis=2)[:, :, 0]  # (b, T)

        # bayes: telescoping logsumexp of the cumulative log-likelihood
        A = np.concatenate([np.zeros((hi - lo, 1, W)), np.cumsum(logq, axis=1)], axis=1)
        A = A + log_prior[None, None, :]
        Z = _logsumexp(A, axis=2)                                              # (b, T+1)
        logp_bayes = Z[:, 1:] - Z[:, :-1]

        sum_w += logp_w.sum(axis=0)
        sum_b += logp_bayes.sum(axis=0)

    per_pos_w = -sum_w / B
    per_pos_b = -sum_b / B
    return {
        "floor_w": float(per_pos_w.mean()),
        "floor_bayes": float(per_pos_b.mean()),
        "floor_w_per_position": per_pos_w,
        "floor_bayes_per_position": per_pos_b,
    }
