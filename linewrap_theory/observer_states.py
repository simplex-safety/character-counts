# The observer state of a line-wrapped text, character by character: the count c on the current line, the
# interval [L, U] of widths still consistent with the lines seen so far, and whether the first chunk of a new
# line is still pending. Every newline is treated as a wrap; chunks are textwrap's own (_split), so hyphenated
# words break exactly as textwrap breaks them. Used by harvest_gemma_cw.py and harvest_gemma_raw.py.

import textwrap

import numpy as np

_wrapper = textwrap.TextWrapper()  # only used for _split (chunk boundaries)


def observer_states(text, prior_lo, prior_hi):
    """Walk the raw text once; return per-char-index state AFTER consuming text[j].

    Arrays: c (chars into current line), L, U (width interval), pending (True between
    a newline and the completion of the next line's first chunk). Every newline is
    treated as a wrap; the trailing document newline creates a pending tail with no
    positions after it, so it never pollutes the pools.
    """
    n = len(text)
    c_a = np.zeros(n, np.int32)
    L_a = np.zeros(n, np.int32)
    U_a = np.zeros(n, np.int32)
    p_a = np.zeros(n, bool)
    L, U = prior_lo, prior_hi
    pending = False
    prev_len = 0     # final length of the line just ended (the l in w <= l + m)
    line_chars = []  # chars of the current line so far
    c = 0
    for j, ch in enumerate(text):
        if ch == "\n":
            if pending:
                # the whole line was a single chunk; it is the moved chunk
                U = min(U, prev_len + len(line_chars))
            prev_len = len(line_chars)
            line_chars = []
            c = 0
            pending = True
        else:
            line_chars.append(ch)
            c = len(line_chars)
            if c > L:
                L = c
            if pending:
                chunks = _wrapper._split("".join(line_chars))
                if len(chunks) >= 2:
                    U = min(U, prev_len + len(chunks[0]))
                    pending = False
        c_a[j] = c
        L_a[j] = L
        U_a[j] = U
        p_a[j] = pending
    return c_a, L_a, U_a, p_a
