# Shared utilities for the multilingual character-count manifold experiment.
#
# The experiment studies the character-count manifold (chars since last newline) that
# language models form on word-wrapped prose, and how that manifold changes when the
# *language* changes — both by translating the same content (FLORES-200 parallel data)
# and by switching to genuinely native prose in the target language (Wikipedia).
#
# Key design points handled here:
#   * Language-aware word wrapping.  English / French wrap at word (space) boundaries;
#     Chinese has no spaces, so it wraps at character boundaries.
#   * Exact char-count labelling via fast-tokenizer offset mappings.  This is robust to
#     byte-level BPE splitting a single CJK character across multiple tokens (a problem
#     for any decode-and-count scheme): we read char counts straight off the original
#     string, then map them onto tokens by their character span.

from __future__ import annotations

import re
import unicodedata

# Conditions in the experiment.  english/translated_* are FLORES-200 (parallel);
# native_* are Wikipedia prose originally written in that language.  The simple-prose
# variant additionally carries Russian and Arabic, both of
# which (like French) word-wrap at space boundaries — only Chinese wraps at chars.
CONDITIONS = ["english", "translated_fr", "translated_zh", "native_fr", "native_zh"]

# Per-condition human-readable labels and the wrapping mode each needs.
CONDITION_META = {
    "english":       {"label": "English",              "wrap": "word", "lang": "en"},
    "translated_fr": {"label": "French — translated",  "wrap": "word", "lang": "fr"},
    "translated_zh": {"label": "Chinese — translated", "wrap": "char", "lang": "zh"},
    "native_fr":     {"label": "French — native",      "wrap": "word", "lang": "fr"},
    "native_zh":     {"label": "Chinese — native",     "wrap": "char", "lang": "zh"},
    "translated_ru": {"label": "Russian — translated", "wrap": "word", "lang": "ru"},
    "native_ru":     {"label": "Russian — native",     "wrap": "word", "lang": "ru"},
    "translated_ar": {"label": "Arabic — translated",  "wrap": "word", "lang": "ar"},
    "native_ar":     {"label": "Arabic — native",      "wrap": "word", "lang": "ar"},
}


# ─── prose <-> example-file IO ──────────────────────────────────────────────────

_EXAMPLE_RE = re.compile(r"EXAMPLE \d+\n")


def normalize_prose(text: str) -> str:
    """Collapse all whitespace (including existing newlines) into single spaces."""
    return " ".join(text.split())


def write_examples(path, proses: list[str]) -> None:
    """Write proses to an EXAMPLE-delimited .txt file (repo convention)."""
    chunks = []
    for i, p in enumerate(proses, start=1):
        chunks.append(f"EXAMPLE {i:04d}\n{normalize_prose(p)}\n")
    path.write_text("\n".join(chunks), encoding="utf-8")


def read_examples(path) -> list[str]:
    """Parse an EXAMPLE-delimited .txt file back into a list of proses."""
    text = path.read_text(encoding="utf-8")
    parts = _EXAMPLE_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def resolve_condition_path(data_dir, cond: str):
    """Locate a condition's `{cond}.txt`, flat in data_dir or in any subfolder.

    Datasets that group conditions into subfolders (e.g. data/multilingual_flores with
    flores/ and native/) are supported transparently: the flat `data_dir/{cond}.txt`
    layout is tried first, then a recursive search for `{cond}.txt` underneath data_dir.
    Returns a pathlib.Path; raises FileNotFoundError if nothing matches.
    """
    from pathlib import Path

    data_dir = Path(data_dir)
    flat = data_dir / f"{cond}.txt"
    if flat.exists():
        return flat
    matches = sorted(data_dir.rglob(f"{cond}.txt"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No {cond}.txt found under {data_dir}")


# ─── language-aware word wrapping ───────────────────────────────────────────────

def wrap_word(text: str, line_width: int) -> str:
    """Greedy word wrap at space boundaries (English / French).

    Strips existing line breaks, then re-inserts '\\n' at the last word boundary that
    keeps each line within *line_width* characters — identical to the procedure that
    built data/linebreak/synthetic_linebreak_k*.txt.
    """
    words = text.split()
    if not words:
        return ""
    lines: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= line_width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)


def wrap_char(text: str, line_width: int) -> str:
    """Greedy character wrap (Chinese): no spaces between units.

    Collapses whitespace to nothing between CJK runs, then breaks every *line_width*
    characters.  This mirrors how CJK text is laid out — there are no word boundaries,
    so a line simply holds up to *line_width* characters.
    """
    # Remove all whitespace; CJK text has none internally.  Keep non-CJK tokens glued
    # by whatever the source had (collapsed).
    chars = list("".join(text.split()))
    if not chars:
        return ""
    lines = ["".join(chars[i : i + line_width]) for i in range(0, len(chars), line_width)]
    return "\n".join(lines)


def wrap_text(text: str, line_width: int, mode: str) -> str:
    if mode == "char":
        return wrap_char(text, line_width)
    return wrap_word(text, line_width)


# ─── exact char-count labelling via offsets ─────────────────────────────────────

def line_char_index(s: str):
    """For each char position c in *s*, the number of non-newline chars on the current
    line strictly before c (i.e. chars since the last '\\n').  Also returns the list of
    all newline char positions so callers can skip the first N lines.
    """
    n = len(s)
    idx = [0] * (n + 1)
    counter = 0
    nl_positions: list[int] = []
    for c in range(n):
        idx[c] = counter
        if s[c] == "\n":
            nl_positions.append(c)
            counter = 0
        else:
            counter += 1
    idx[n] = counter
    return idx, nl_positions


def char_counts_from_offsets(text: str, offsets, max_k: int, skip_lines: int = 1):
    """Assign a char-count label k to each token from its (start, end) char span.

    k = chars-since-last-newline at the token's start position.  The first ``skip_lines``
    lines are excluded: collection begins only after the model has wrapped a few lines and
    "locked onto" the latent line width, so early transient positions don't pollute the
    per-k means (skip_lines=1 — the default — reproduces the original "skip the first
    line" behaviour).  Special/empty-span tokens, tokens whose start char is a newline,
    and out-of-range k also get label -1 (excluded).  Returns a list len == n_tokens.
    """
    idx, nl_positions = line_char_index(text)
    # cutoff = char index of the skip_lines-th newline; tokens at/before it are dropped.
    if len(nl_positions) < max(1, skip_lines):
        return [-1] * len(offsets)
    cutoff = nl_positions[max(1, skip_lines) - 1]
    labels = []
    for (st, en) in offsets:
        if en <= st:                  # special / empty-span token
            labels.append(-1)
            continue
        if st <= cutoff:              # within the first skip_lines lines
            labels.append(-1)
            continue
        if text[st] == "\n":
            labels.append(-1)
            continue
        k = idx[st]
        labels.append(k if 0 <= k <= max_k else -1)
    return labels


def line_width_labels(text: str, offsets, line_width: int, skip_lines: int = 1):
    """Label tokens with the document's line-width constraint ``line_width``.

    The paper finds the line width is represented *on the newline token* (once the model
    has seen a few lines and established the constraint).  So we label only newline tokens
    (start char == '\\n') after the first ``skip_lines`` lines; every other token gets -1.
    Returns a list of ints len == n_tokens (mirrors char_counts_from_offsets' contract).
    """
    labels = [-1] * len(offsets)
    nl_seen = 0
    for ti, (st, en) in enumerate(offsets):
        if en <= st:
            continue
        if text[st] == "\n":
            nl_seen += 1
            if nl_seen > skip_lines:
                labels[ti] = line_width
    return labels


# ─── misc ───────────────────────────────────────────────────────────────────────

def is_cjk(ch: str) -> bool:
    try:
        return "CJK" in unicodedata.name(ch)
    except ValueError:
        return False
