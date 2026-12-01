"""Direct, fast token sampler for nonergodic linewrap processes.

The general NonErgodicGenerativeProcess.generate Python-loops over every component and
scans the full sequence, which makes XLA compilation pathological at many components
(131 widths x ctx 1024 → minutes per fusion module). But linewrap is trivial to sample
directly: pick a line width, then emit char-tokens (uniform over token_chars) advancing the
char position, emitting a newline + deferring the token whenever it would overflow. This is
O(seq) per sequence, vectorized over the batch in numpy — no JAX, no compilation.

It also returns the exact per-position features (char_in_line, line_idx, width), so offline
analysis needs no belief tracking either.

Token convention (matches `matrices.linewrap`): char tokens 0..n_tok-1 map to token_chars[k]
characters; newline = token n_tok. Fresh-line start (char position 0).
"""

from __future__ import annotations

import numpy as np


def build_pattern_sets(seed, width_min=20, width_max=80, n_patterns=512, n_reserved_widths=4,
                       n_heldout_patterns=10, n_heldout_width_patterns=10, max_len=5, lengths=None,
                       length_weights=None):
    """Deterministically build the train + held-out cyclic-width pattern sets from a seed.

    A "pattern" is an ordered tuple of 1..max_len DISTINCT line-widths (e.g. (45, 30, 60)),
    interpreted cyclically by the sampler. Order matters: (45, 30) != (30, 60).

    Splits the width range into `n_reserved_widths` HELD-OUT widths (never trained) and the rest
    (`train_widths`). Returns three disjoint pattern sets:
      - train                  : `n_patterns` unique patterns over train_widths only
      - heldout_patterns       : novel ORDERINGS/combos of train_widths, pruned to be disjoint
                                 from train (tests generalization to unseen patterns of seen widths)
      - heldout_width_patterns : patterns each containing >=1 reserved width (tests unseen widths)

    Pure function of (seed, counts) -> identical sets everywhere (trainer + offline analysis).
    Returns (train, heldout_patterns, heldout_width_patterns, reserved_widths, train_widths) as
    lists of int-tuples / int-lists.
    """
    rng = np.random.default_rng(seed)
    all_widths = np.arange(int(width_min), int(width_max) + 1)
    if n_reserved_widths >= len(all_widths):
        raise ValueError(f"n_reserved_widths={n_reserved_widths} >= #widths={len(all_widths)}")
    perm = rng.permutation(all_widths)
    reserved_widths = sorted(int(w) for w in perm[:n_reserved_widths])
    train_widths = sorted(int(w) for w in perm[n_reserved_widths:])
    # Allowed cycle lengths: explicit `lengths` (e.g. [1,2,3,4,5,7,8] with 6 held out for the
    # interpolation probe) or the full {1..max_len}. Capped at the number of available widths.
    if lengths is not None:
        keep = [(int(l), (float(length_weights[i]) if length_weights is not None else 1.0))
                for i, l in enumerate(lengths) if 1 <= int(l) <= len(train_widths)]
        allowed_lengths = [l for l, _ in keep]
        _lw = np.asarray([w for _, w in keep], dtype=float)
    else:
        allowed_lengths = list(range(1, min(int(max_len), len(train_widths)) + 1))
        _lw = np.ones(len(allowed_lengths), dtype=float)
    if not allowed_lengths:
        raise ValueError("build_pattern_sets: no valid cycle lengths")
    _lw = _lw / _lw.sum()
    max_allowed = max(allowed_lengths)

    def _klen():
        return int(rng.choice(allowed_lengths, p=_lw))

    def _sample(pool, k):
        return tuple(int(w) for w in rng.choice(pool, size=k, replace=False))

    def _fill(target, gen, exclude):
        """Collect `target` unique patterns from `gen()`, skipping any tuple in `exclude` (a set
        that also accumulates the accepted ones so the result is self-unique)."""
        out = []
        guard = 0
        cap = 1000 * max(1, target) + 1000
        while len(out) < target:
            pat = gen()
            guard += 1
            if pat not in exclude:
                exclude.add(pat)
                out.append(pat)
            if guard > cap:
                raise RuntimeError(f"could not reach {target} unique patterns (got {len(out)})")
        return out

    # 1. Train: unique patterns over train_widths.
    train_set = set()
    train = _fill(n_patterns, lambda: _sample(train_widths, _klen()), train_set)

    # 2. Held-out patterns: novel orderings/combos of SEEN widths, pruned vs train (train_set still
    #    in `seen` so collisions with train are skipped; held patterns also self-unique).
    seen = set(train_set)
    heldout_patterns = _fill(n_heldout_patterns, lambda: _sample(train_widths, _klen()), seen)

    # 3. Held-out-WIDTH patterns: each forces >=1 reserved width (=> auto-disjoint from train/held).
    def _sample_with_reserved():
        k = _klen()
        n_res = min(int(rng.integers(1, k + 1)), len(reserved_widths))
        res_part = rng.choice(reserved_widths, size=n_res, replace=False)
        n_tr = k - n_res
        tr_part = (rng.choice(train_widths, size=n_tr, replace=False)
                   if n_tr > 0 else np.array([], dtype=np.int64))
        combined = np.concatenate([res_part, tr_part]).astype(np.int64)
        rng.shuffle(combined)
        return tuple(int(w) for w in combined)

    heldout_width_patterns = _fill(n_heldout_width_patterns, _sample_with_reserved, set())

    # --- invariants ---
    reserved_set = set(reserved_widths)
    train_t, held_t, hw_t = set(train), set(heldout_patterns), set(heldout_width_patterns)
    assert len(train) == n_patterns and len(train_t) == n_patterns, "train not unique / wrong count"
    assert len(heldout_patterns) == n_heldout_patterns and len(held_t) == n_heldout_patterns
    assert len(heldout_width_patterns) == n_heldout_width_patterns and len(hw_t) == n_heldout_width_patterns
    assert train_t.isdisjoint(held_t) and train_t.isdisjoint(hw_t) and held_t.isdisjoint(hw_t), "sets overlap"
    for grp, name, allow_reserved in ((train, "train", False), (heldout_patterns, "heldout", False),
                                      (heldout_width_patterns, "heldout_width", True)):
        for pat in grp:
            assert 1 <= len(pat) <= max_allowed and len(pat) in allowed_lengths, (name, pat)
            assert len(set(pat)) == len(pat), f"{name} pattern has repeated width: {pat}"
            assert all(width_min <= w <= width_max for w in pat), (name, pat)
            has_res = any(w in reserved_set for w in pat)
            if allow_reserved:
                assert has_res, f"heldout_width pattern lacks a reserved width: {pat}"
            else:
                assert not has_res, f"{name} pattern uses a reserved width: {pat}"
    return train, heldout_patterns, heldout_width_patterns, reserved_widths, train_widths


def sample_random_patterns(rng, n, widths, max_len=5, min_len=1, exclude=None, unique=False,
                           lengths=None, length_weights=None):
    """Draw `n` ordered cyclic-width patterns i.i.d. from the true distribution.

    Each pattern: a length k, then k DISTINCT widths from `widths` in random order. The length is drawn
    from an explicit `lengths` list if given (e.g. [1,2,3,4,5,7,8] to hold out length 6, or [6] /
    [9,10] for the interpolation / extrapolation probes), otherwise from {min_len..max_len}.
    `length_weights` (aligned to `lengths`) sets the per-length probability — None = uniform over
    lengths; pass e.g. counts P(W,k) to sample uniformly over the PATTERN space (which makes long
    cycles dominate), or k for a gentler tilt toward longer cycles.
    Any tuple in `exclude` is skipped (resampled). `unique=False` gives i.i.d. draws WITH repeats;
    `unique=True` makes the returned `n` patterns mutually distinct (a fixed held-out eval set).
    """
    widths = list(widths)
    exclude = set(exclude) if exclude else set()
    if lengths is not None:
        keep = [(int(l), (float(length_weights[i]) if length_weights is not None else 1.0))
                for i, l in enumerate(lengths) if 1 <= int(l) <= len(widths)]
        allowed = [l for l, _ in keep]
        wts = np.asarray([w for _, w in keep], dtype=float)
    else:
        hi = min(int(max_len), len(widths))
        lo = max(1, min(int(min_len), hi))
        allowed = list(range(lo, hi + 1))
        wts = np.ones(len(allowed), dtype=float)
    if not allowed:
        raise ValueError("sample_random_patterns: no valid lengths to sample from")
    p = wts / wts.sum()
    out, seen = [], set()
    guard, cap = 0, 1000 * max(1, n) + 1000
    while len(out) < n:
        k = int(rng.choice(allowed, p=p))
        pat = tuple(int(w) for w in rng.choice(widths, size=k, replace=False))
        guard += 1
        if guard > cap:
            raise RuntimeError(f"sample_random_patterns: could not draw {n} (got {len(out)})")
        if pat in exclude:
            continue
        if unique:
            if pat in seen:
                continue
            seen.add(pat)
        out.append(pat)
    return out


def remap_language_tokens(toks, language, n_tok):
    """Relabel char tokens into per-sequence LANGUAGE alphabets with a SHARED newline.

    Language 0 keeps char ids 0..n_tok-1; the newline stays id n_tok for every language; language
    l >= 1 uses ids l*n_tok+1 .. (l+1)*n_tok. (n_tok=7, 2 languages: lang0 chars 0-6, newline 7,
    lang1 chars 8-14; BOS goes at n_languages*n_tok+1 = 15.) Same latent process, disjoint surface
    alphabets — the language is immediately observable from any char token.
    """
    toks = np.asarray(toks)
    lang = np.asarray(language, dtype=np.int64).reshape(-1, 1)
    offset = np.where(lang > 0, lang * n_tok + 1, 0)
    return np.where(toks < n_tok, toks + offset, toks)


def canonical_language_tokens(toks, n_tok):
    """Inverse of remap_language_tokens: map every language's char ids back to 0..n_tok-1.

    The shared newline (id n_tok) is preserved. Do NOT pass BOS/EOS positions through this (the
    trainer's labels are exactly the emitted tokens, so this is safe there).
    """
    toks = np.asarray(toks)
    out = toks.copy()
    m = toks > n_tok
    out[m] = (toks[m] - n_tok - 1) % n_tok
    return out


def oracle_floor_logprobs(toks, char_in, width, token_chars, token_weights=None):
    """Pattern-known oracle floor: per-position -ln p(realized token | pattern, observed prefix).

    The only randomness in the sampler is the uniform candidate draw, so conditioned on the pattern
    (i.e. knowing the current width w and fill pos at every position) the true next-token
    distribution has a closed form. With n_tok char tokens and f = #{k : pos + token_chars[k] <= w}:
      - ordinary position:        P(char k, fitting) = 1/n_tok each;  P(newline) = (n_tok - f)/n_tok
      - deferred slot (position right after a newline): the emission is the candidate parked at the
        overflow, uniform over the tokens that did NOT fit there: P(k) = 1/(n_tok - f_prev).
    No predictor (even knowing the pattern) can beat this; model_CE - floor = cycle-inference cost
    + model imperfection. Averaged over realized tokens it unbiasedly estimates the conditional
    entropy given the pattern.

    With `token_weights` (a per-char-token pmf p_k instead of the uniform 1/n_tok) the same
    closed form generalizes: at an ordinary position P(char k) = p_k if the token fits and
    P(newline) = sum over the non-fitting k of p_k; at a deferred slot P(k) = p_k restricted and
    renormalized over the tokens that did NOT fit. token_weights=None keeps the original uniform
    expressions verbatim, so existing callers get bit-identical floats.

    Args are the (B, T) arrays returned by the samplers; `width` may be per-position (patterns mode)
    or per-seq (broadcast). Aligns 1:1 with the trainer's labels (labels == toks when eos is None).
    Returns (B, T) float64 of -ln p.
    """
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars)
    NL = n_tok
    tw = normalize_token_weights(token_weights, n_tok)
    toks = np.asarray(toks)
    char_in = np.asarray(char_in)
    B, T = toks.shape
    width = np.broadcast_to(np.asarray(width).reshape(B, -1), (B, T)) if np.asarray(width).ndim == 1 \
        else np.asarray(width)

    # fill BEFORE each step: 0 at t=0 (fresh-line start), else char_in[t-1] (0 right after a newline)
    pos_before = np.zeros((B, T), dtype=np.int64)
    pos_before[:, 1:] = char_in[:, :-1]
    # fits[:, :, k] = "candidate k would fit at this position" (width[:, t] is the width of the
    # line token t belongs to, recorded pre-advance, so the newline position itself carries the
    # OLD line's width)
    fits = pos_before[:, :, None] + token_chars[None, None, :] <= width[:, :, None]

    is_nl = toks == NL
    deferred = np.zeros((B, T), dtype=bool)
    deferred[:, 1:] = is_nl[:, :-1]          # the slot right after a newline emits the parked token

    if tw is None:
        f = fits.sum(axis=2)                                     # number of fitting candidates
        f_prev = np.zeros((B, T), dtype=np.int64)
        f_prev[:, 1:] = f[:, :-1]                                # fit count at the overflow moment
        p = np.full((B, T), 1.0 / n_tok)
        p = np.where(is_nl, (n_tok - f) / n_tok, p)              # newline: all non-fitting candidates
        p = np.where(deferred, 1.0 / np.maximum(n_tok - f_prev, 1), p)
    else:
        pk = tw[np.clip(toks, 0, n_tok - 1)]                     # p of the realized char token
        # summed over the NON-fitting tokens directly: 1 - (fitting mass) rounds to a small
        # NEGATIVE number when everything fits, and log() of that is NaN.
        miss_mass = ((~fits) * tw[None, None, :]).sum(axis=2)
        miss_prev = np.zeros((B, T), dtype=np.float64)
        miss_prev[:, 1:] = miss_mass[:, :-1]                     # non-fitting mass at the overflow
        p = pk
        p = np.where(is_nl, miss_mass, p)
        p = np.where(deferred, pk / np.maximum(miss_prev, 1e-300), p)
    return -np.log(p)


def chimeric_relabel(toks, langs, n_tok, rng, mode="token"):
    """Relabel canonical char tokens (0..n_tok-1) into a CHIMERA: each char token's surface id is
    borrowed from a language drawn randomly from `langs`. The shared newline (id n_tok) and BOS
    (id > n_tok) are untouched, so the latent line-wrapping process is unchanged — only the surface
    alphabet is scrambled across languages. Tests FUNCTIONAL interchangeability: if the model reads a
    token's char-width regardless of which language it came from, line-tracking (newline prediction)
    survives the chimera.

      mode='token'     : every char token independently drawn from a random language in `langs`.
      mode='charcount' : per sequence, each char-VALUE is fixed to one random language (a consistent
                         'pidgin').
    Returns (relabeled_toks, src_lang) where src_lang gives the source language per position
    (-1 at newline/BOS), for decomposing loss by which language a token was drawn from.
    """
    toks = np.asarray(toks)
    langs = np.asarray(list(langs), dtype=np.int64)
    B, T = toks.shape
    is_char = toks < n_tok
    if mode == "token":
        pick = langs[rng.integers(0, len(langs), size=(B, T))]
    elif mode == "charcount":
        pick = np.zeros((B, T), dtype=np.int64)
        for b in range(B):
            vmap = langs[rng.integers(0, len(langs), size=n_tok)]   # char-value -> language
            pick[b] = vmap[np.clip(toks[b], 0, n_tok - 1)]
    else:
        raise ValueError(mode)
    offset = np.where(pick > 0, pick * n_tok + 1, 0)
    out = np.where(is_char, toks + offset, toks)
    src = np.where(is_char, pick, -1)
    return out, src


def true_newline_prob(toks, char_in, width, token_chars, token_weights=None):
    """Per-position TRUE probability of a newline, P(newline | pattern, prefix), as a (B, T) array.

    Same closed form as oracle_floor_logprobs but returns the Bernoulli newline parameter at every
    position (not just the realized token's logprob): (n_tok - f)/n_tok at an ordinary position, and
    0 at a deferred slot (right after a newline, the parked char must be emitted). `toks` is used only
    to locate deferred slots. This is the reference for the BINARY newline-decision gap — a proper
    scoring rule on the newline event that, unlike a gap restricted to realized-newline positions,
    penalizes false positives too (so it can't be gamed by over-predicting newlines).

    `token_weights` (per-char-token pmf) generalizes the hazard to (mass of non-fitting
    candidates); None keeps the uniform (n_tok - f)/n_tok expression verbatim."""
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars)
    NL = n_tok
    tw = normalize_token_weights(token_weights, n_tok)
    toks = np.asarray(toks)
    char_in = np.asarray(char_in)
    B, T = toks.shape
    width = np.broadcast_to(np.asarray(width).reshape(B, -1), (B, T)) if np.asarray(width).ndim == 1 \
        else np.asarray(width)
    pos_before = np.zeros((B, T), dtype=np.int64)
    pos_before[:, 1:] = char_in[:, :-1]
    fits = pos_before[:, :, None] + token_chars[None, None, :] <= width[:, :, None]
    deferred = np.zeros((B, T), dtype=bool)
    deferred[:, 1:] = (toks[:, :-1] == NL)
    if tw is None:
        p_nl = (n_tok - fits.sum(axis=2)) / n_tok
    else:
        p_nl = ((~fits) * tw[None, None, :]).sum(axis=2)
    return np.where(deferred, 0.0, p_nl)


def sample_secret_count_tokens(rng, batch, n_emit, pairs, n_tok, comp=None):
    """Sample sequences for the SECRET-COUNT process (scriptorium_secrets).

    Each ergodic component is a pair (secret s, threshold k): tokens are drawn uniformly from the
    n_tok char tokens; when the secret has occurred k times since the last newline, the NEXT emission
    is the newline (id n_tok), the counter resets, and the line cycle repeats. One (s, k) per
    sequence. Fresh-line start (count 0).

    Returns (tokens, count_in_line, line_idx, k_thr, secret):
      tokens        (batch, n_emit)  char tokens 0..n_tok-1, newline = n_tok
      count_in_line (batch, n_emit)  occurrences of the secret so far in the current line AFTER each
                                     emission (0 at a newline) — the analogue of char_in_line
      line_idx      (batch, n_emit)  running newline count
      k_thr         (batch, n_emit)  the threshold k (constant per seq; per-position for tooling parity)
      secret        (batch,)         the secret token id per sequence

    `comp` (len batch) optionally assigns each sequence its pair index (default: uniform over pairs).
    """
    pairs = [(int(s), int(k)) for s, k in pairs]
    K = len(pairs)
    NL = int(n_tok)
    if comp is None:
        comp = rng.integers(0, K, size=batch)
    else:
        comp = np.asarray(comp, dtype=np.int64)
    sec = np.asarray([pairs[c][0] for c in comp], dtype=np.int64)
    kth = np.asarray([pairs[c][1] for c in comp], dtype=np.int64)

    toks = np.zeros((batch, n_emit), dtype=np.int64)
    count_in = np.zeros((batch, n_emit), dtype=np.int64)
    line_idx = np.zeros((batch, n_emit), dtype=np.int64)
    cnt = np.zeros(batch, dtype=np.int64)
    lines = np.zeros(batch, dtype=np.int64)
    for t in range(n_emit):
        force_nl = cnt >= kth
        draw = rng.integers(0, n_tok, size=batch)
        emit = np.where(force_nl, NL, draw)
        toks[:, t] = emit
        cnt = np.where(force_nl, 0, cnt + (draw == sec))
        lines = np.where(force_nl, lines + 1, lines)
        count_in[:, t] = cnt
        line_idx[:, t] = lines
    k_thr = np.repeat(kth[:, None], n_emit, axis=1)
    return toks, count_in, line_idx, k_thr, sec


def make_secret_inputs_labels(rng, batch, sequence_len, pairs, n_tok, bos_token=None, comp=None):
    """(inputs, labels, feats) for the secret-count process, mirroring make_inputs_labels.

    feats uses the CANONICAL keys so all downstream tooling (manifold, PCA colors, gap plumbing)
    works unchanged: char_in_line := secret-occurrence count, width := threshold k (per-position).
    """
    toks, count_in, line_idx, k_thr, sec = sample_secret_count_tokens(
        rng, batch, sequence_len, pairs, n_tok, comp=comp)
    full = toks
    if bos_token is not None:
        full = np.concatenate([np.full((batch, 1), int(bos_token), dtype=np.int64), full], axis=1)
    inputs = full[:, :-1]
    labels = full[:, 1:] if bos_token is None else full[:, 1:]
    feats = {"char_in_line": count_in, "line_idx": line_idx, "width": k_thr,
             "secret": sec, "language": np.zeros(batch, dtype=np.int64)}
    return inputs, labels, feats


def secret_bayes_logprobs(toks, pairs, n_tok):
    """EXACT Bayes-ideal per-position -ln p for the secret-count process.

    The ideal observer knows the process and the prior (uniform over `pairs`) but not the realized
    (s, k). Every pair consistent with the prefix has IDENTICAL likelihood (prob 1 at its forced
    newlines, 1/n_tok elsewhere — and consistency means its forced newlines coincide with the
    realized ones), so the posterior is uniform over the consistent set. With M consistent pairs of
    which m force a newline at this position: P(newline) = m/M and P(each char) = (1 - m/M)/n_tok.
    Inconsistent pairs are eliminated forever at their first disagreement. The realized pair must be
    in `pairs` (always consistent -> M >= 1).

    This sits between the model and the pattern-known floor: bayes >= floor everywhere, with equality
    once the posterior collapses to one pair. bayes - floor = irreducible in-context inference cost.
    """
    toks = np.asarray(toks)
    B, T = toks.shape
    NL = int(n_tok)
    s_arr = np.asarray([int(s) for s, _ in pairs])[None, :]
    k_arr = np.asarray([int(k) for _, k in pairs])[None, :]
    P = s_arr.shape[1]
    alive = np.ones((B, P), bool)
    cnt = np.zeros((B, P), np.int64)
    out = np.zeros((B, T))
    for t in range(T):
        forced = cnt >= k_arr
        M = alive.sum(axis=1)
        m = (alive & forced).sum(axis=1)
        tok = toks[:, t]
        is_nl = tok == NL
        p_nl = m / np.maximum(M, 1)
        p_tok = np.where(is_nl, p_nl, (1.0 - p_nl) / n_tok)
        out[:, t] = -np.log(np.maximum(p_tok, 1e-300))
        consistent = np.where(is_nl[:, None], forced, ~forced)
        alive &= consistent
        hit = (~is_nl)[:, None] & (tok[:, None] == s_arr)
        cnt = np.where(is_nl[:, None], 0, cnt + hit)
    return out


def secret_floor_logprobs(toks, n_tok):
    """Pattern-known oracle floor for the secret-count process.

    Given (s, k), the newline is DETERMINISTIC (emitted exactly when the count reaches k) and every
    other position is uniform over the n_tok char tokens. So -ln p = 0 at newline positions and
    ln(n_tok) elsewhere. The entire model-minus-floor gap is (s, k) inference cost + model error.
    """
    toks = np.asarray(toks)
    return np.where(toks == int(n_tok), 0.0, np.log(float(n_tok)))


def make_secret_languages_batch(rng, batch, sequence_len, token_chars, *, train_widths, train_lengths,
                                pairs, n_languages, bos_patterns, bos_secrets, secret_task_p=0.5,
                                pattern_exclude=None, pattern_weights=None, process_ids=None):
    """scriptorium_secret_languages: ONE batch multiplexing TWO line-counting tasks, task signaled by
    BOS. Each sequence independently is either the PATTERNS task (cyclic line-width counting; newline on
    width overflow) or the SECRETS task (count the latent secret token to threshold k; newline on the
    k-th occurrence), chosen with P(secrets)=`secret_task_p`. Each sequence also draws one of
    `n_languages` disjoint char alphabets (shared newline). Two BOS ids tag the task:
    `bos_patterns` / `bos_secrets`.

    Token layout (n_tok = len(token_chars)): lang0 chars 0..n_tok-1, shared newline = n_tok, lang l>=1
    chars l*n_tok+1.., then bos_patterns = n_languages*n_tok+1, bos_secrets = +2 -> d_vocab =
    n_languages*n_tok+3.

    Emission: uniform over char tokens, OR (process_ids given) each language uses its semantic emission
    process for BOTH tasks (process_ids[language] -> SEMANTIC_PROCESSES id).

    Returns (inputs, labels, feats). feats uses CANONICAL counting keys so per-task tooling works:
    char_in_line (chars-into-line OR secret-count), width (line width OR threshold k), line_idx,
    language, task (0=patterns, 1=secrets), secret (canonical 0..n_tok-1 for secrets, -1 for patterns).
    """
    n_tok = len(token_chars)
    is_secret = rng.random(batch) < float(secret_task_p)
    language = (rng.integers(0, int(n_languages), size=batch) if int(n_languages) > 1
                else np.zeros(batch, dtype=np.int64))
    toks = np.zeros((batch, sequence_len), np.int64)
    char_in = np.zeros((batch, sequence_len), np.int64)
    width = np.zeros((batch, sequence_len), np.int64)
    line_idx = np.zeros((batch, sequence_len), np.int64)
    secret = np.full(batch, -1, np.int64)
    pidx = np.where(~is_secret)[0]
    sidx = np.where(is_secret)[0]

    if len(pidx):
        pats = sample_random_patterns(rng, len(pidx), train_widths, lengths=train_lengths,
                                      exclude=pattern_exclude)
        if process_ids is None:
            pt, pc, pl, pw = sample_linewrap_pattern_tokens(rng, len(pidx), sequence_len, pats,
                                                            token_chars, pattern_weights)
        else:
            proc = np.asarray(process_ids, dtype=np.int64)[language[pidx]]
            pt, pc, pl, pw, _ = sample_semantic_tokens(rng, len(pidx), sequence_len, pats, token_chars,
                                                       proc_ids=proc)
        toks[pidx] = pt; char_in[pidx] = pc; line_idx[pidx] = pl; width[pidx] = pw
    if len(sidx):
        if process_ids is None:
            st, sc, sl, sk, ssec = sample_secret_count_tokens(rng, len(sidx), sequence_len, pairs, n_tok)
        else:
            proc = np.asarray(process_ids, dtype=np.int64)[language[sidx]]
            st, sc, sl, sk, ssec = sample_secret_count_semantic_tokens(
                rng, len(sidx), sequence_len, pairs, token_chars, proc_ids=proc)
        toks[sidx] = st; char_in[sidx] = sc; line_idx[sidx] = sl; width[sidx] = sk; secret[sidx] = ssec

    if int(n_languages) > 1:
        toks = remap_language_tokens(toks, language, n_tok)        # chars -> per-lang alphabet, newline kept
    bos = np.where(is_secret, int(bos_secrets), int(bos_patterns))[:, None]
    full = np.concatenate([bos, toks], axis=1)
    inputs, labels = full[:, :-1], full[:, 1:]
    feats = {"char_in_line": char_in, "line_idx": line_idx, "width": width, "language": language,
             "task": is_secret.astype(np.int64), "secret": secret}
    return inputs, labels, feats


def normalize_token_weights(token_weights, n_tok):
    """Optional per-char-token pmf -> (n_tok,) float array, or None for "uniform".

    Returning None (rather than a uniform array) for the default is deliberate: callers branch
    on it and keep their original uniform code path, so every pre-existing config draws exactly
    the same RNG values and computes exactly the same floats as before this feature existed.
    """
    if token_weights is None:
        return None
    w = np.asarray([float(x) for x in token_weights], dtype=np.float64)
    if w.shape != (n_tok,):
        raise ValueError(f"token_weights has shape {w.shape}, expected ({n_tok},)")
    if np.any(w < 0):
        raise ValueError(f"token_weights must be non-negative, got {w}")
    tot = float(w.sum())
    if tot <= 0:
        raise ValueError("token_weights must sum to a positive number")
    return w / tot


def sample_linewrap_tokens(rng, batch, n_emit, w_maxes, token_chars, weights=None,
                           token_weights=None):
    """Sample `batch` linewrap token sequences of length `n_emit`.

    Returns (tokens, char_in_line, line_idx, width), each int array:
      tokens       (batch, n_emit)  emitted tokens (char tokens 0..n_tok-1, newline=n_tok)
      char_in_line (batch, n_emit)  chars into current line AFTER each token (0 at newline)
      line_idx     (batch, n_emit)  running newline count
      width        (batch,)         the line width sampled for each sequence

    `weights` is the per-WIDTH mixture pmf (which ergodic component a sequence comes from).
    `token_weights` is the per-CHAR-TOKEN pmf (which candidate token is intended at each step);
    None = uniform over the char tokens, which is the historical behaviour and keeps the RNG
    stream (rng.integers) bit-identical to the pre-token_weights code.
    """
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars)
    NL = n_tok
    tw = normalize_token_weights(token_weights, n_tok)
    w_arr = np.asarray([int(w) for w in w_maxes], dtype=np.int64)
    K = len(w_arr)
    p = np.asarray(weights, float) if weights is not None else np.full(K, 1.0 / K)
    p = p / p.sum()

    comp = rng.choice(K, size=batch, p=p)
    width = w_arr[comp]                                  # (batch,)

    toks = np.zeros((batch, n_emit), dtype=np.int64)
    char_in = np.zeros((batch, n_emit), dtype=np.int64)
    line_idx = np.zeros((batch, n_emit), dtype=np.int64)

    pos = np.zeros(batch, dtype=np.int64)                # chars into current line
    pending = np.full(batch, -1, dtype=np.int64)         # deferred token after a newline (-1 = none)
    lines = np.zeros(batch, dtype=np.int64)

    for t in range(n_emit):
        # candidate char token: uniform (historical path, untouched) or drawn from token_weights
        k = (rng.integers(0, n_tok, size=batch) if tw is None
             else rng.choice(n_tok, size=batch, p=tw))
        ck = token_chars[k]
        has_pending = pending >= 0
        overflow = (~has_pending) & (pos + ck > width)

        emit = np.where(has_pending, pending, k)
        emit = np.where(overflow, NL, emit)
        toks[:, t] = emit

        # next pos: pending -> token_chars[pending]; advance -> pos+ck; overflow -> 0
        pend_chars = token_chars[np.clip(pending, 0, n_tok - 1)]
        new_pos = np.where(has_pending, pend_chars, pos)
        adv = (~has_pending) & (~overflow)
        new_pos = np.where(adv, pos + ck, new_pos)
        new_pos = np.where(overflow, 0, new_pos)

        new_pending = np.where(overflow, k, -1)
        new_lines = np.where(overflow, lines + 1, lines)

        pos, pending, lines = new_pos, new_pending, new_lines
        char_in[:, t] = pos
        line_idx[:, t] = lines

    return toks, char_in, line_idx, width


def sample_linewrap_pattern_tokens(rng, batch, n_emit, patterns, token_chars, weights=None, comp=None):
    """Sample `batch` linewrap sequences whose line-widths follow an ORDERED CYCLIC PATTERN.

    Each ergodic component is one pattern = a tuple of 1..L distinct widths read cyclically:
    pattern (45, 30, 60) emits a 45-char line, ⏎, a 30-char line, ⏎, a 60-char line, ⏎, 45..., etc.
    Identical token convention and overflow/pending mechanics as `sample_linewrap_tokens`; the only
    difference is the per-line width comes from the pattern position instead of a per-seq constant,
    so `width` is returned PER-POSITION (batch, n_emit) rather than per-seq.

    Returns (tokens, char_in_line, line_idx, width), each int array of shape (batch, n_emit).
    With a single-width pattern [[w]] and weights=None this reduces bit-for-bit to
    sample_linewrap_tokens(rng, batch, n_emit, [w], token_chars).

    `comp` (optional, len `batch`): explicit per-sequence pattern assignment. Default None ->
    comp = rng.choice(K, p=weights). Pass comp=arange(batch) with len(patterns)==batch to give every
    sequence its OWN pattern (used by the infinite/true-distribution training mode).
    """
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars)
    NL = n_tok

    pats = [tuple(int(w) for w in p) for p in patterns]
    K = len(pats)
    Lmax = max(len(p) for p in pats)
    pat_mat = np.zeros((K, Lmax), dtype=np.int64)
    pat_len = np.zeros(K, dtype=np.int64)
    for i, p in enumerate(pats):
        pat_len[i] = len(p)
        pat_mat[i, :len(p)] = p
        if len(p) < Lmax:
            pat_mat[i, len(p):] = p[0]                    # pad (never read: pat_pos < seq_len)
    if comp is None:
        prob = np.asarray(weights, float) if weights is not None else np.full(K, 1.0 / K)
        prob = prob / prob.sum()
        comp = rng.choice(K, size=batch, p=prob)
    else:
        comp = np.asarray(comp, dtype=np.int64)
    seq_pat = pat_mat[comp]                               # (batch, Lmax)
    seq_len = pat_len[comp]                               # (batch,)
    arange = np.arange(batch)

    toks = np.zeros((batch, n_emit), dtype=np.int64)
    char_in = np.zeros((batch, n_emit), dtype=np.int64)
    line_idx = np.zeros((batch, n_emit), dtype=np.int64)
    width = np.zeros((batch, n_emit), dtype=np.int64)

    pos = np.zeros(batch, dtype=np.int64)                # chars into current line
    pending = np.full(batch, -1, dtype=np.int64)         # deferred token after a newline (-1 = none)
    lines = np.zeros(batch, dtype=np.int64)
    pat_pos = np.zeros(batch, dtype=np.int64)            # index into the seq's pattern (the active width)

    for t in range(n_emit):
        k = rng.integers(0, n_tok, size=batch)           # candidate char token
        ck = token_chars[k]
        cur_width = seq_pat[arange, pat_pos]             # width of the line currently being filled
        has_pending = pending >= 0
        overflow = (~has_pending) & (pos + ck > cur_width)

        emit = np.where(has_pending, pending, k)
        emit = np.where(overflow, NL, emit)
        toks[:, t] = emit

        pend_chars = token_chars[np.clip(pending, 0, n_tok - 1)]
        new_pos = np.where(has_pending, pend_chars, pos)
        adv = (~has_pending) & (~overflow)
        new_pos = np.where(adv, pos + ck, new_pos)
        new_pos = np.where(overflow, 0, new_pos)

        new_pending = np.where(overflow, k, -1)
        new_lines = np.where(overflow, lines + 1, lines)
        # On overflow we start the next line -> advance to the next width in the pattern.
        new_pat_pos = np.where(overflow, (pat_pos + 1) % seq_len, pat_pos)

        width[:, t] = cur_width                          # the line this token belongs to (pre-advance)
        pos, pending, lines, pat_pos = new_pos, new_pending, new_lines, new_pat_pos
        char_in[:, t] = pos
        line_idx[:, t] = lines

    return toks, char_in, line_idx, width


# ===================== DUAL-COUNT (scriptorium_dualcount) =====================
# ONE stream, TWO independent counters running at once:
#   - w1 (line width): every char token's width advances char_in_line; overflow past w1 emits
#     newline1 (id n_tok) and DEFERS the token to the next line (standard linewrap).
#   - w2 (secret width): a FIXED ~1/3 subset of char tokens are "special"; their widths advance a
#     SECOND accumulator secret_in; when it crosses w2 the NEXT emission is newline2 (id n_tok+1) and
#     the accumulator resets. (mirror of w1 but over the special subset, threshold-crossing like the
#     secrets task — no deferral, so the shared char stream is never removed by the secret counter.)
# The two counters are fully independent: newline1 resets only char_in_line, newline2 resets only
# secret_in, and each newline is zero-width for the OTHER counter. A special token feeds BOTH.
# Priority when both are ready: newline2 (a pending secret-newline) is emitted before the next char,
# so newline1 and newline2 never collide on the same position. Everything is deterministic given the
# latent (w1, w2, fixed special set) except the uniform char draw -> exact oracle floor is returned.

def sample_dualcount_tokens(rng, batch, n_emit, w1_arr, w2_arr, token_chars, special_mask,
                            w1_p=None, w2_p=None):
    """Sample `batch` dual-counter sequences of length `n_emit`.

    w1_arr, w2_arr : 1-D arrays of candidate line / secret widths (each seq draws one of each,
                     independently, with optional weights w1_p / w2_p).
    special_mask   : (n_tok,) bool — one FIXED special set for every sequence (model learns it
                     in-weights); OR (batch, n_tok) bool — a per-sequence special set (the RANDOM /
                     in-context variant, where the model must infer each sequence's set from the
                     newline2 timing). Which char tokens count toward the secret (w2) accumulator.

    Returns dict with (batch, n_emit) int arrays unless noted:
      tokens      char tokens 0..n_tok-1, newline1 = n_tok, newline2 = n_tok+1
      char_in     char_in_line AFTER each emission (0 at newline1; unchanged at newline2)
      secret_in   special-char accumulator AFTER each emission (0 at newline2; unchanged at newline1)
      line1_idx   running newline1 count        line2_idx  running newline2 count
      floor_logp  (B,n_emit) float — exact pattern-known oracle -ln p(token | latent, prefix)
      w1, w2      (batch,) the per-seq widths
    """
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars)
    NL1, NL2 = n_tok, n_tok + 1
    special_mask = np.asarray(special_mask, dtype=bool)
    sm = np.broadcast_to(special_mask, (batch, n_tok)) if special_mask.ndim == 1 else special_mask
    arange = np.arange(batch)
    w1_arr = np.asarray([int(w) for w in w1_arr], dtype=np.int64)
    w2_arr = np.asarray([int(w) for w in w2_arr], dtype=np.int64)

    def _draw(arr, p):
        pr = (np.asarray(p, float) if p is not None else np.full(len(arr), 1.0 / len(arr)))
        return arr[rng.choice(len(arr), size=batch, p=pr / pr.sum())]
    w1 = _draw(w1_arr, w1_p)
    w2 = _draw(w2_arr, w2_p)

    toks = np.zeros((batch, n_emit), dtype=np.int64)
    char_in = np.zeros((batch, n_emit), dtype=np.int64)
    secret_in = np.zeros((batch, n_emit), dtype=np.int64)
    line1 = np.zeros((batch, n_emit), dtype=np.int64)
    line2 = np.zeros((batch, n_emit), dtype=np.int64)
    floor = np.zeros((batch, n_emit), dtype=np.float64)

    pos1 = np.zeros(batch, dtype=np.int64)               # chars into current line
    pos2 = np.zeros(batch, dtype=np.int64)               # special-char accumulator
    pending = np.full(batch, -1, dtype=np.int64)         # deferred char after a newline1 (-1 = none)
    nl2_due = np.zeros(batch, dtype=bool)                # a newline2 must be emitted before next char
    L1 = np.zeros(batch, dtype=np.int64)
    L2 = np.zeros(batch, dtype=np.int64)

    for t in range(n_emit):
        draw = rng.integers(0, n_tok, size=batch)
        cdraw = token_chars[draw]
        has_pend = pending >= 0
        overflow1 = (~has_pend) & (pos1 + cdraw > w1)
        # f1 = #candidates that fit the current line (for the newline1 floor probability)
        f1 = (pos1[:, None] + token_chars[None, :] <= w1[:, None]).sum(axis=1)

        # action category: 0 newline2 | 1 deferred char | 2 newline1 | 3 fresh fitting char
        cat = np.full(batch, 3, dtype=np.int64)
        cat = np.where((~nl2_due) & (~has_pend) & overflow1, 2, cat)
        cat = np.where((~nl2_due) & has_pend, 1, cat)
        cat = np.where(nl2_due, 0, cat)

        kc = np.where(cat == 1, pending, draw)           # char id placed (valid where cat in {1,3})
        ckc = token_chars[np.clip(kc, 0, n_tok - 1)]
        placed = (cat == 1) | (cat == 3)
        plc_special = placed & sm[arange, np.clip(kc, 0, n_tok - 1)]

        emit = np.select([cat == 0, cat == 1, cat == 2], [NL2, kc, NL1], default=draw)
        toks[:, t] = emit

        # floor: deterministic positions (NL2, deferred char) -> p=1; fresh char -> 1/n_tok;
        # newline1 -> (n_tok - f1)/n_tok
        lp = np.zeros(batch, dtype=np.float64)
        lp = np.where(cat == 3, np.log(n_tok), lp)
        lp = np.where(cat == 2, -np.log(np.maximum(n_tok - f1, 1) / n_tok), lp)
        floor[:, t] = lp

        new_pos1 = np.where(cat == 2, 0, np.where(placed, pos1 + ckc, pos1))
        new_pos2 = np.where(cat == 0, 0, np.where(plc_special, pos2 + ckc, pos2))
        new_pending = np.where(cat == 2, draw, -1)
        crossed = plc_special & (new_pos2 >= w2)          # special char just pushed accumulator past w2
        new_nl2_due = crossed
        L1 = L1 + (cat == 2)
        L2 = L2 + (cat == 0)

        pos1, pos2, pending, nl2_due = new_pos1, new_pos2, new_pending, new_nl2_due
        char_in[:, t] = pos1
        secret_in[:, t] = pos2
        line1[:, t] = L1
        line2[:, t] = L2

    return {"tokens": toks, "char_in": char_in, "secret_in": secret_in,
            "line1_idx": line1, "line2_idx": line2, "floor_logp": floor, "w1": w1, "w2": w2}


def make_dualcount_inputs_labels(rng, batch, sequence_len, w1_arr, w2_arr, token_chars, special_mask,
                                 bos_token=None, w1_p=None, w2_p=None, special_mode="fixed", n_special=None):
    """BOS-prepended (inputs, labels) for the dual-count task + the per-position feature dict.
    inputs = full[:, :-1], labels = full[:, 1:]; feats align with labels (eos is never used here).

    special_mode='fixed'  : use `special_mask` (the same set for every sequence; learned in-weights).
    special_mode='random' : draw a FRESH random special set of size `n_special` per sequence (the
                            in-context variant). `special_mask` is then used only for its size if
                            n_special is None. feats['special_mask'] returns the per-seq (batch,n_tok)
                            set so offline analysis can recover which tokens were special."""
    n_tok = len(token_chars)
    mask = np.asarray(special_mask, dtype=bool)
    if special_mode == "random":
        k = int(n_special if n_special is not None else int(mask.sum()))
        sm = np.zeros((batch, n_tok), dtype=bool)
        for b in range(batch):
            sm[b, rng.choice(n_tok, size=k, replace=False)] = True
    else:
        sm = mask
    d = sample_dualcount_tokens(rng, batch, sequence_len, w1_arr, w2_arr, token_chars, sm,
                                w1_p=w1_p, w2_p=w2_p)
    full = d["tokens"]
    if bos_token is not None:
        full = np.concatenate([np.full((batch, 1), int(bos_token), dtype=np.int64), full], axis=1)
    inputs, labels = full[:, :-1], full[:, 1:]
    feats = {"char_in_line": d["char_in"], "secret_in": d["secret_in"], "line1_idx": d["line1_idx"],
             "line2_idx": d["line2_idx"], "floor_logp": d["floor_logp"], "w1": d["w1"], "w2": d["w2"],
             "special_mask": (sm if sm.ndim == 2 else np.broadcast_to(sm, (batch, n_tok)))}
    return inputs, labels, feats


# ===================== SEMANTIC languages (scriptorium_semantics) =====================
# Each language has its OWN char-emission process (not uniform), on the SAME cyclic-width line-wrap
# backbone. Char tokens are width indices 0..n_tok-1 (= token_chars). The process generates the width
# stream; the wrapping inserts newlines on overflow (deferred token carried to next line).
#   0-6  : iid (uniform/peaked) -> order-1 Markov (adjacent/sticky/bouncy) -> windowed (recency*).
#   7-10 : richer correlational structure beyond order-1 — ORDER-2 algebraic + delayed-copy/induction.
#          All keep FULL SUPPORT: structured target gets STRUCT_P mass, the rest uniform, so every
#          token retains >= (1-STRUCT_P)/n_tok probability (no zero-prob tokens). Use the recency
#          window for lag>=2; rows without enough history fall back to uniform.
SEMANTIC_PROCESSES = ["uniform", "peaked", "adjacent", "sticky", "bouncy", "recency", "recency_short",
                      "modsum2", "momentum", "copy3", "copy5", "modprod"]
STRUCT_P = 0.5              # mass on the structured target for processes 7-10 (rest uniform)
RECENCY_WINDOW = 7          # buffer width; recency uses all 7, recency_short uses the last 3
SHORT_RECENCY_WINDOW = 3


def _peaked_pmf(n_tok):
    """Unimodal iid pmf peaked at the center index."""
    i = np.arange(n_tok)
    w = np.exp(-((i - (n_tok - 1) / 2.0) ** 2) / (2 * 1.5 ** 2))
    return w / w.sum()


def _emission_probs(proc, prev, window, n_tok, peaked, struct_p=STRUCT_P):
    """(B, n_tok) next-char-width distribution per row, given process id, previous index (-1 if none),
    and recency window (B, RECENCY_WINDOW) of recent indices (-1 padded). Fully vectorized.

    `struct_p` (default module STRUCT_P=0.5) is the mass on the structured target for the ALGEBRAIC
    processes 7-11 (modsum2/momentum/copy3/copy5/modprod) only; the rest is spread uniformly, so the
    target gets struct_p + (1-struct_p)/n_tok and every other token (1-struct_p)/n_tok. The order-1
    Markov / windowed processes (adjacent/sticky/bouncy/recency*) have their OWN hardcoded mixing and
    are NOT affected by struct_p."""
    B = proc.shape[0]
    idx = np.arange(n_tok)
    P = np.full((B, n_tok), 1.0 / n_tok)              # default (uniform, and Markov rows w/ no prev)
    has_prev = prev >= 0

    # 1 peaked (iid)
    m = proc == 1
    if m.any():
        P[m] = peaked

    # 2 adjacent: P(prev±1)=0.25 each existing; remaining mass uniform over the rest (incl self)
    m = (proc == 2) & has_prev
    if m.any():
        pr = prev[m]
        neigh = np.zeros((m.sum(), n_tok), bool)
        for d in (-1, 1):
            j = pr + d
            ok = (j >= 0) & (j < n_tok)
            neigh[np.arange(m.sum())[ok], j[ok]] = True
        nn = neigh.sum(1)                              # # existing neighbors (1 or 2)
        rest_mass = 1.0 - 0.25 * nn
        n_rest = n_tok - nn
        Pm = np.where(neigh, 0.25, rest_mass[:, None] / n_rest[:, None])
        P[m] = Pm

    # 3 sticky: P(prev)=0.30; 0.70 uniform over the other n_tok-1
    m = (proc == 3) & has_prev
    if m.any():
        Pm = np.full((m.sum(), n_tok), 0.70 / (n_tok - 1))
        Pm[np.arange(m.sum()), prev[m]] = 0.30
        P[m] = Pm

    # 4 bouncy: P(i) ∝ |i-prev| for |i-prev|>=2, ~0 for self/neighbors (furthest most likely)
    m = (proc == 4) & has_prev
    if m.any():
        dist = np.abs(idx[None, :] - prev[m][:, None]).astype(float)
        wgt = np.where(dist >= 2, dist, 0.0)
        wgt = np.where(wgt.sum(1, keepdims=True) > 0, wgt, 1.0)   # fallback uniform if none qualify
        P[m] = wgt / wgt.sum(1, keepdims=True)

    # 5/6 recency: 20% uniform over distinct widths SEEN in the window, 80% over unseen.
    #   proc 5 (recency) uses the full RECENCY_WINDOW; proc 6 (recency_short) only the last
    #   SHORT_RECENCY_WINDOW columns (same mechanism, shorter memory). The window buffer is
    #   maintained at RECENCY_WINDOW width regardless, so [-SHORT:] is the most-recent slice.
    for rproc, wcols in ((5, RECENCY_WINDOW), (6, SHORT_RECENCY_WINDOW)):
        m = proc == rproc
        if not m.any():
            continue
        win = window[m][:, -wcols:]                    # (n, wcols)
        seen = np.zeros((m.sum(), n_tok), bool)
        for w in range(win.shape[1]):
            ok = win[:, w] >= 0
            seen[np.arange(m.sum())[ok], win[ok, w]] = True
        n_seen = seen.sum(1); n_unseen = n_tok - n_seen
        Pm = np.zeros((m.sum(), n_tok))
        both = (n_seen > 0) & (n_unseen > 0)           # 0.2 over seen, 0.8 over unseen
        Pm[both] = np.where(seen[both], 0.2 / n_seen[both, None], 0.8 / n_unseen[both, None])
        Pm[n_seen == 0] = 1.0 / n_tok                  # empty window -> uniform
        Pm[n_unseen == 0] = 1.0 / n_tok                # all seen -> uniform over seen
        P[m] = Pm

    # 7-10 order-2+/algebraic (full support: STRUCT_P on the structured target, rest uniform). lag>=2
    # reads the recency window; rows lacking the needed history keep the default uniform.
    w1 = window[:, -1]; w2 = window[:, -2]; w3 = window[:, -3]; w5 = window[:, -5]
    has2 = (w1 >= 0) & (w2 >= 0); has3 = has2 & (w3 >= 0); has5 = w5 >= 0
    for pid, tgt_all, need in (
            (7, (w1 + w2) % n_tok, has2),        # modsum2 : next = (prev1 + prev2) mod n   (additive)
            (8, (2 * w1 - w2) % n_tok, has2),    # momentum: next = prev1 + (prev1 - prev2)  (extrapolate)
            (9, w3 % n_tok, has3),               # copy3   : next = token 3 back             (lag-3 induction)
            (10, w5 % n_tok, has5),              # copy5   : next = token 5 back             (lag-5 induction)
            (11, (w1 * w2) % n_tok, has2)):      # modprod : next = (prev1 * prev2) mod n    (multiplicative)
        m = (proc == pid) & need
        if m.any():
            tgt = tgt_all[m]
            Pm = np.full((int(m.sum()), n_tok), (1.0 - struct_p) / n_tok)
            Pm[np.arange(int(m.sum())), tgt] += struct_p
            P[m] = Pm
    return P


def _sample_rows(probs, rng):
    """Draw one index per row from (B, n_tok) probs."""
    cdf = np.cumsum(probs, axis=1)
    r = rng.random(probs.shape[0])[:, None]
    return (r < cdf).argmax(1)


def sample_semantic_tokens(rng, batch, n_emit, patterns, token_chars, proc_ids, comp=None, struct_p=None):
    """Cyclic-width line-wrap sampler where each sequence's char widths follow a per-language EMISSION
    PROCESS (proc_ids[i] in 0..5; see SEMANTIC_PROCESSES) instead of uniform. Returns
    (tokens, char_in_line, line_idx, width, floor_logp) — floor_logp is the EXACT pattern+process-known
    oracle -ln p(realized token): -ln process_prob at char positions, -ln P(overflow) at newlines, and
    the renormalized non-fitting prob at deferred slots.

    `struct_p` (None -> module STRUCT_P=0.5) sets the structured-target mass for algebraic processes
    7-11 only (see _emission_probs); the floor is computed from the same probs so it stays exact."""
    sp = STRUCT_P if struct_p is None else float(struct_p)
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars); NL = n_tok
    peaked = _peaked_pmf(n_tok)
    pats = [tuple(int(w) for w in p) for p in patterns]
    K = len(pats); Lmax = max(len(p) for p in pats)
    pat_mat = np.zeros((K, Lmax), dtype=np.int64); pat_len = np.zeros(K, dtype=np.int64)
    for i, p in enumerate(pats):
        pat_len[i] = len(p); pat_mat[i, :len(p)] = p
        if len(p) < Lmax:
            pat_mat[i, len(p):] = p[0]
    comp = np.arange(batch) if comp is None else np.asarray(comp, dtype=np.int64)
    proc_ids = np.asarray(proc_ids, dtype=np.int64)
    seq_pat = pat_mat[comp]; seq_len = pat_len[comp]; arange = np.arange(batch)

    toks = np.zeros((batch, n_emit), np.int64); char_in = np.zeros((batch, n_emit), np.int64)
    line_idx = np.zeros((batch, n_emit), np.int64); width = np.zeros((batch, n_emit), np.int64)
    floor_logp = np.zeros((batch, n_emit))
    pos = np.zeros(batch, np.int64); pending = np.full(batch, -1, np.int64)
    lines = np.zeros(batch, np.int64); pat_pos = np.zeros(batch, np.int64)
    prev = np.full(batch, -1, np.int64)
    window = np.full((batch, RECENCY_WINDOW), -1, np.int64)
    prev_probs = np.full((batch, n_tok), 1.0 / n_tok); prev_pnl = np.ones(batch)

    for t in range(n_emit):
        probs = _emission_probs(proc_ids, prev, window, n_tok, peaked, struct_p=sp)
        k = _sample_rows(probs, rng)
        ck = token_chars[k]
        cur_width = seq_pat[arange, pat_pos]
        has_pending = pending >= 0
        fits = (pos[:, None] + token_chars[None, :]) <= cur_width[:, None]    # (B, n_tok)
        p_nl = (probs * (~fits)).sum(1)                                       # P(this draw overflows)
        overflow = (~has_pending) & (pos + ck > cur_width)

        emit = np.where(has_pending, pending, np.where(overflow, NL, k))
        toks[:, t] = emit
        # exact oracle floor at this position
        fl = np.empty(batch)
        char_row = (~has_pending) & (~overflow)
        fl[char_row] = -np.log(np.maximum(probs[arange, k][char_row], 1e-12))
        fl[overflow] = -np.log(np.maximum(p_nl[overflow], 1e-12))
        if has_pending.any():
            num = prev_probs[arange, np.clip(pending, 0, n_tok - 1)]
            fl[has_pending] = -np.log(np.maximum((num / np.maximum(prev_pnl, 1e-12))[has_pending], 1e-12))
        floor_logp[:, t] = fl

        # advance line state (same mechanics as the uniform sampler)
        pend_chars = token_chars[np.clip(pending, 0, n_tok - 1)]
        new_pos = np.where(has_pending, pend_chars, pos)
        new_pos = np.where(char_row, pos + ck, new_pos)
        new_pos = np.where(overflow, 0, new_pos)
        new_pending = np.where(overflow, k, -1)
        new_lines = np.where(overflow, lines + 1, lines)
        new_pat_pos = np.where(overflow, (pat_pos + 1) % seq_len, pat_pos)
        width[:, t] = cur_width

        # update process state for rows that DREW a fresh char this step (not the deferred-emit rows)
        drew = ~has_pending
        prev = np.where(drew, k, prev)
        if drew.any():
            window[drew] = np.concatenate([window[drew, 1:], k[drew, None]], axis=1)
        prev_probs, prev_pnl = probs, p_nl
        pos, pending, lines, pat_pos = new_pos, new_pending, new_lines, new_pat_pos
        char_in[:, t] = pos; line_idx[:, t] = lines

    return toks, char_in, line_idx, width, floor_logp


def sample_secret_count_semantic_tokens(rng, batch, n_emit, pairs, token_chars, proc_ids, comp=None):
    """SECRET-COUNT process with per-language SEMANTIC char emission (the secret-count analogue of
    sample_semantic_tokens). Same newline rule as sample_secret_count_tokens — after the secret's k-th
    occurrence in a line the newline (id n_tok) is forced — but each char is drawn from the language's
    emission process (proc_ids[i]; SEMANTIC_PROCESSES) instead of uniform. The emission state (prev
    char, recency window) is a continuous stream and is NOT reset at newlines (newlines are inserted,
    not drawn), matching sample_semantic_tokens. Returns (tokens, count_in_line, line_idx, k_thr,
    secret); count/k mirror char_in_line/width so downstream tooling is unchanged. floor (process-known)
    is exposed via the same convention used elsewhere: -ln P_emission(char), 0 at the forced newline."""
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars); NL = n_tok
    peaked = _peaked_pmf(n_tok)
    pairs = [(int(s), int(k)) for s, k in pairs]; K = len(pairs)
    comp = rng.integers(0, K, size=batch) if comp is None else np.asarray(comp, dtype=np.int64)
    sec = np.asarray([pairs[c][0] for c in comp], dtype=np.int64)
    kth = np.asarray([pairs[c][1] for c in comp], dtype=np.int64)
    proc_ids = np.asarray(proc_ids, dtype=np.int64); arange = np.arange(batch)

    toks = np.zeros((batch, n_emit), np.int64); count_in = np.zeros((batch, n_emit), np.int64)
    line_idx = np.zeros((batch, n_emit), np.int64); floor_logp = np.zeros((batch, n_emit))
    cnt = np.zeros(batch, np.int64); lines = np.zeros(batch, np.int64)
    prev = np.full(batch, -1, np.int64); window = np.full((batch, RECENCY_WINDOW), -1, np.int64)

    for t in range(n_emit):
        probs = _emission_probs(proc_ids, prev, window, n_tok, peaked)
        force_nl = cnt >= kth
        draw = _sample_rows(probs, rng)
        emit = np.where(force_nl, NL, draw)
        toks[:, t] = emit
        floor_logp[:, t] = np.where(force_nl, 0.0, -np.log(np.maximum(probs[arange, draw], 1e-12)))
        cnt = np.where(force_nl, 0, cnt + (draw == sec))
        lines = np.where(force_nl, lines + 1, lines)
        count_in[:, t] = cnt; line_idx[:, t] = lines
        drew = ~force_nl                                       # update emission state only on real char draws
        prev = np.where(drew, draw, prev)
        if drew.any():
            window[drew] = np.concatenate([window[drew, 1:], draw[drew, None]], axis=1)
    k_thr = np.repeat(kth[:, None], n_emit, axis=1)
    return toks, count_in, line_idx, k_thr, sec


def make_inputs_labels(rng, batch, sequence_len, w_maxes, token_chars, weights=None,
                       bos_token=None, eos_token=None, patterns=None, comp=None, n_languages=1,
                       semantic=False, process_ids=None, shared_vocab=False, per_language_bos=False,
                       struct_p=None, tokens_per_cc=1, mixed_bos_p=None, token_weights=None):
    """Build (inputs, labels) numpy arrays matching generate_data_batch's BOS/EOS convention.

    Generates `sequence_len` emitted tokens, prepends BOS / appends EOS, then
    inputs = full[:, :-1], labels = full[:, 1:]. Also returns the feature dict for the
    emitted (non-BOS) positions so callers can tag activations without beliefs.

    If `patterns` is given (a list of ordered cyclic width-patterns), uses the cyclic-pattern
    sampler and `feats["width"]` is per-position (batch, sequence_len); otherwise uses the
    fixed-width sampler over `w_maxes` and `feats["width"]` is per-seq (batch,).

    `n_languages > 1`: each sequence draws a language uniformly and its char tokens are relabeled
    into that language's alphabet (shared newline) via remap_language_tokens; feats["language"] is
    the per-seq language id. The latent process (widths/cycles/fills) is language-independent.
    The language draw happens AFTER token sampling, so n_languages=1 batches are bit-identical to
    the pre-language code for the same seed.

    `shared_vocab=True`: SKIP the per-language relabeling — every language keeps the canonical
    alphabet (chars 0..n_tok-1, newline n_tok). The language is then NOT observable from char
    tokens; whether it is observable at all is set by `per_language_bos`:
      - per_language_bos=False (flavor A): one shared BOS (`bos_token`) — no explicit language
        signal, the model must infer the active process from in-context statistics.
        d_vocab = n_tok + 2 (with BOS).
      - per_language_bos=True  (flavor B): each sequence's BOS is `bos_token + language` (so pass
        bos_token = n_tok + 1 as the BASE id; languages get n_tok+1 .. n_tok+n_languages).
        d_vocab = n_tok + 1 + n_languages.
    (Language draw / RNG consumption is identical to the disjoint path, so for the same seed the
    shared-vocab labels are exactly canonical_language_tokens(disjoint labels).)
    `tokens_per_cc=m > 1` (shared_vocab only): the "multiple surface tokens per character count"
    extension — canonical char k relabels to one of m surface ids {k*m..k*m+m-1} uniformly per
    emission, newline -> n_tok*m, floor gains +ln(m) at char positions. See the block below.

    `token_weights` (fixed-width path only): per-CHAR-TOKEN selection pmf, i.e. how likely each
    character count is at each emission. None (default) = uniform over token_chars, exactly the
    historical behaviour with an unchanged RNG stream. Non-uniform weights are what make the
    "empirical gemma token-length" variant of the line-wrap process; the matching exact floor is
    in training_unified/linewrap_floors.py (and oracle_floor_logprobs takes the same argument).

    `mixed_bos_p=p` (third BOS flavor): per sequence, with prob p the GENERIC shared BOS
    (`bos_token`), else the language's SPECIFIC BOS (`bos_token`+1+language). Overrides
    per_language_bos. feats["bos_generic"] marks the generic-BOS sequences.
    """
    floor_logp = None
    if semantic:
        # SEMANTIC mode: language id == emission-process id (processes 0..n_languages-1), drawn FIRST
        # since the char process depends on it; then relabel into that language's alphabet.
        language = (rng.integers(0, int(n_languages), size=batch) if int(n_languages) > 1
                    else np.zeros(batch, dtype=np.int64))
        # process_ids maps language-index -> emission-process id (SEMANTIC_PROCESSES). Default is
        # identity (process == language), so language i uses process i. Pass an explicit list to use
        # an arbitrary subset, e.g. [1,2,3,4,5,6] to drop uniform and add recency_short.
        proc = (language if process_ids is None
                else np.asarray(process_ids, dtype=np.int64)[language])
        toks, char_in, line_idx, width, floor_logp = sample_semantic_tokens(
            rng, batch, sequence_len, patterns, token_chars, proc_ids=proc, comp=comp, struct_p=struct_p)
        if int(n_languages) > 1 and not shared_vocab:
            toks = remap_language_tokens(toks, language, len(token_chars))
    elif patterns is not None:
        toks, char_in, line_idx, width = sample_linewrap_pattern_tokens(
            rng, batch, sequence_len, patterns, token_chars, weights, comp=comp)
        language = np.zeros(batch, dtype=np.int64)
        if int(n_languages) > 1:
            language = rng.integers(0, int(n_languages), size=batch)
            if not shared_vocab:
                toks = remap_language_tokens(toks, language, len(token_chars))
    else:
        toks, char_in, line_idx, width = sample_linewrap_tokens(
            rng, batch, sequence_len, w_maxes, token_chars, weights, token_weights=token_weights)
        language = np.zeros(batch, dtype=np.int64)
        if int(n_languages) > 1:
            language = rng.integers(0, int(n_languages), size=batch)
            if not shared_vocab:
                toks = remap_language_tokens(toks, language, len(token_chars))
    tokens_per_cc = int(tokens_per_cc or 1)
    if tokens_per_cc > 1:
        # MULTIPLE SURFACE TOKENS PER CHARACTER COUNT (the extension hooked at the identity relabel;
        # shared_vocab only): canonical char symbol k (0..n_tok-1) -> one of tokens_per_cc surface
        # ids {k*m .. k*m+m-1}, drawn UNIFORMLY at emission time (a deferred/parked char gets its
        # surface when actually emitted). newline -> n_tok*m; the BOS base id becomes n_tok*m + 1
        # (pass bos_token accordingly); d_vocab = n_tok*m + 1 + n_bos. The oracle floor gains a flat
        # +ln(m) at char positions (the surface draw is pure noise on top of the CC process), so
        # gap-above-floor still measures CC-structure learning. The surface draws consume rng AFTER
        # all canonical sampling, so tokens_per_cc=1 batches stay bit-identical for the same seed.
        assert shared_vocab, "tokens_per_cc > 1 is only defined for the shared-vocab flavors"
        m = tokens_per_cc
        n_tok_ = len(token_chars)
        is_char = toks < n_tok_
        surf = toks * m + rng.integers(0, m, size=toks.shape)
        toks = np.where(is_char, surf, n_tok_ * m).astype(np.int64)
        if floor_logp is not None:
            floor_logp = floor_logp + np.log(float(m)) * is_char
    full = toks
    feats_extra = {}
    if bos_token is not None:
        if mixed_bos_p is not None:
            # MIXED BOS (third flavor): per-sequence coin — with prob mixed_bos_p the GENERIC
            # shared BOS (id bos_token), else the language's SPECIFIC BOS (bos_token+1+language,
            # so generic=57, specific=58..57+n_languages for the 8-tok layout). The coin is drawn
            # AFTER all token/surface sampling, so the emitted token stream (and floor) is
            # bit-identical to the shared-BOS flavor at the same seed. d_vocab = base + 1 + n_langs.
            generic = rng.random(batch) < float(mixed_bos_p)
            bos_col = np.where(generic[:, None], int(bos_token),
                               int(bos_token) + 1 + language[:, None].astype(np.int64))
            feats_extra["bos_generic"] = generic
        elif per_language_bos:
            bos_col = int(bos_token) + language[:, None].astype(np.int64)
        else:
            bos_col = np.full((batch, 1), int(bos_token), dtype=np.int64)
        full = np.concatenate([bos_col, full], axis=1)
    if eos_token is not None:
        full = np.concatenate([full, np.full((batch, 1), int(eos_token), dtype=np.int64)], axis=1)
    inputs = full[:, :-1]
    labels = full[:, 1:]
    feats = {"char_in_line": char_in, "line_idx": line_idx, "width": width, "language": language,
             **feats_extra}
    if floor_logp is not None:
        feats["floor_logp"] = floor_logp        # exact per-process oracle floor (semantic mode)
    return inputs, labels, feats


# ===================== DUAL-COUNT + SEMANTIC + MULTI-LANGUAGE (scriptorium_dualcount) =====================
# The hardest variant: BOTH counters at once, on top of per-language SEMANTIC emission and cyclic-width
# line-wrap. w1 = cyclic multi-width pattern (newline1 on overflow, deferral); w2 = secret width over a
# per-sequence RANDOM special subset (newline2 on threshold crossing). Char draws come from the
# language's emission process (not uniform); the oracle floor uses the process probabilities. The two
# counters stay independent (each newline zero-width for the other). canonical chars 0..n_tok-1,
# newline1=n_tok, newline2=n_tok+1 — relabelled into per-language alphabets (2 shared newlines) afterward.

def sample_dualcount_semantic_tokens(rng, batch, n_emit, patterns, w2_arr, token_chars, special_mask,
                                     proc_ids, comp=None, w2_p=None):
    """Dual-counter + semantic + cyclic-width sampler. Returns a dict of (batch, n_emit) arrays
    (canonical token ids) plus the exact process-known oracle floor. See module section header."""
    token_chars = np.asarray([int(c) for c in token_chars], dtype=np.int64)
    n_tok = len(token_chars); NL1, NL2 = n_tok, n_tok + 1
    peaked = _peaked_pmf(n_tok)
    pats = [tuple(int(w) for w in p) for p in patterns]
    K = len(pats); Lmax = max(len(p) for p in pats)
    pat_mat = np.zeros((K, Lmax), dtype=np.int64); pat_len = np.zeros(K, dtype=np.int64)
    for i, p in enumerate(pats):
        pat_len[i] = len(p); pat_mat[i, :len(p)] = p
        if len(p) < Lmax:
            pat_mat[i, len(p):] = p[0]
    comp = np.arange(batch) if comp is None else np.asarray(comp, dtype=np.int64)
    seq_pat = pat_mat[comp]; seq_len = pat_len[comp]
    proc_ids = np.asarray(proc_ids, dtype=np.int64); arange = np.arange(batch)
    special_mask = np.asarray(special_mask, dtype=bool)
    sm = np.broadcast_to(special_mask, (batch, n_tok)) if special_mask.ndim == 1 else special_mask
    w2_arr = np.asarray([int(w) for w in w2_arr], dtype=np.int64)
    w2p = (np.asarray(w2_p, float) if w2_p is not None else np.full(len(w2_arr), 1.0 / len(w2_arr)))
    w2 = w2_arr[rng.choice(len(w2_arr), size=batch, p=w2p / w2p.sum())]

    toks = np.zeros((batch, n_emit), np.int64); char_in = np.zeros((batch, n_emit), np.int64)
    secret_in = np.zeros((batch, n_emit), np.int64); line1 = np.zeros((batch, n_emit), np.int64)
    line2 = np.zeros((batch, n_emit), np.int64); width = np.zeros((batch, n_emit), np.int64)
    floor = np.zeros((batch, n_emit))
    pos1 = np.zeros(batch, np.int64); pos2 = np.zeros(batch, np.int64)
    pending = np.full(batch, -1, np.int64); nl2_due = np.zeros(batch, bool)
    L1 = np.zeros(batch, np.int64); L2 = np.zeros(batch, np.int64); pat_pos = np.zeros(batch, np.int64)
    prev = np.full(batch, -1, np.int64); window = np.full((batch, RECENCY_WINDOW), -1, np.int64)
    prev_probs = np.full((batch, n_tok), 1.0 / n_tok); prev_pnl = np.ones(batch)

    for t in range(n_emit):
        probs = _emission_probs(proc_ids, prev, window, n_tok, peaked)
        k = _sample_rows(probs, rng); ck = token_chars[k]
        cur_width = seq_pat[arange, pat_pos]
        has_pend = pending >= 0
        fits = (pos1[:, None] + token_chars[None, :]) <= cur_width[:, None]
        p_nl = (probs * (~fits)).sum(1)                       # P(draw overflows w1) under the process
        overflow1 = (~has_pend) & (pos1 + ck > cur_width)

        cat = np.full(batch, 3, np.int64)                     # 0 NL2 | 1 deferred | 2 NL1 | 3 fresh char
        cat = np.where((~nl2_due) & (~has_pend) & overflow1, 2, cat)
        cat = np.where((~nl2_due) & has_pend, 1, cat)
        cat = np.where(nl2_due, 0, cat)

        kc = np.where(cat == 1, pending, k); ckc = token_chars[np.clip(kc, 0, n_tok - 1)]
        placed = (cat == 1) | (cat == 3)
        plc_special = placed & sm[arange, np.clip(kc, 0, n_tok - 1)]
        toks[:, t] = np.select([cat == 0, cat == 1, cat == 2], [NL2, kc, NL1], default=k)

        fl = np.zeros(batch)
        fl = np.where(cat == 3, -np.log(np.maximum(probs[arange, k], 1e-12)), fl)
        fl = np.where(cat == 2, -np.log(np.maximum(p_nl, 1e-12)), fl)
        if (cat == 1).any():
            num = prev_probs[arange, np.clip(pending, 0, n_tok - 1)]
            fl = np.where(cat == 1, -np.log(np.maximum(num / np.maximum(prev_pnl, 1e-12), 1e-12)), fl)
        floor[:, t] = fl                                      # cat 0 (NL2) stays 0 — deterministic

        new_pos1 = np.where(cat == 2, 0, np.where(placed, pos1 + ckc, pos1))
        new_pos2 = np.where(cat == 0, 0, np.where(plc_special, pos2 + ckc, pos2))
        new_pending = np.where(cat == 2, k, -1)
        new_nl2_due = plc_special & (new_pos2 >= w2)
        new_pat_pos = np.where(cat == 2, (pat_pos + 1) % seq_len, pat_pos)
        width[:, t] = cur_width
        L1 = L1 + (cat == 2); L2 = L2 + (cat == 0)
        drew = (cat == 2) | (cat == 3)                        # rows that consumed a fresh draw
        prev = np.where(drew, k, prev)
        if drew.any():
            window[drew] = np.concatenate([window[drew, 1:], k[drew, None]], axis=1)
        prev_probs, prev_pnl = probs, p_nl
        pos1, pos2, pending, nl2_due, pat_pos = new_pos1, new_pos2, new_pending, new_nl2_due, new_pat_pos
        char_in[:, t] = pos1; secret_in[:, t] = pos2; line1[:, t] = L1; line2[:, t] = L2

    return {"tokens": toks, "char_in": char_in, "secret_in": secret_in, "line1_idx": line1,
            "line2_idx": line2, "width": width, "w2": w2, "floor_logp": floor}


def remap_dualcount_languages(toks, langs, n_tok, n_languages):
    """Relabel canonical dual-count tokens into per-language alphabets with TWO shared newlines.
    char ids 0..n_tok-1 -> + lang*n_tok; newline1 (n_tok) -> n_languages*n_tok; newline2 (n_tok+1) ->
    n_languages*n_tok+1. (BOS, added by the caller, is n_languages*n_tok+2.) Bijective per language,
    so the oracle floor — computed on canonical ids — is unchanged."""
    toks = np.asarray(toks); langs = np.asarray(langs, np.int64)
    is_char = toks < n_tok
    out = np.where(is_char, toks + langs[:, None] * n_tok, toks)
    out = np.where(toks == n_tok, n_languages * n_tok, out)
    out = np.where(toks == n_tok + 1, n_languages * n_tok + 1, out)
    return out


def make_dualcount_semantic_inputs_labels(rng, batch, sequence_len, patterns, w2_arr, token_chars,
                                          n_languages, process_ids, special_mask, bos_token=None,
                                          special_mode="random", n_special=None, w2_p=None, comp=None):
    """BOS-prepended (inputs, labels) + feats for the dual-count + semantic + multi-language task.
    Language is drawn first (it sets BOTH the emission process and the alphabet); the special subset
    is per-sequence random (special_mode='random') or one fixed canonical set ('fixed')."""
    n_tok = len(token_chars)
    language = (rng.integers(0, int(n_languages), size=batch) if int(n_languages) > 1
                else np.zeros(batch, np.int64))
    proc = (np.asarray(process_ids, np.int64)[language] if process_ids is not None else language)
    mask = np.asarray(special_mask, bool)
    if special_mode == "random":
        ksp = int(n_special if n_special is not None else int(mask.sum()))
        sm = np.zeros((batch, n_tok), bool)
        for b in range(batch):
            sm[b, rng.choice(n_tok, size=ksp, replace=False)] = True
    else:
        sm = mask
    d = sample_dualcount_semantic_tokens(rng, batch, sequence_len, patterns, w2_arr, token_chars, sm,
                                         proc, comp=comp, w2_p=w2_p)
    toks = remap_dualcount_languages(d["tokens"], language, n_tok, int(n_languages))
    full = toks
    if bos_token is not None:
        full = np.concatenate([np.full((batch, 1), int(bos_token), np.int64), full], axis=1)
    inputs, labels = full[:, :-1], full[:, 1:]
    feats = {"char_in_line": d["char_in"], "secret_in": d["secret_in"], "line1_idx": d["line1_idx"],
             "line2_idx": d["line2_idx"], "width": d["width"], "w2": d["w2"], "floor_logp": d["floor_logp"],
             "language": language, "process": proc,
             "special_mask": (sm if sm.ndim == 2 else np.broadcast_to(sm, (batch, n_tok)))}
    return inputs, labels, feats
