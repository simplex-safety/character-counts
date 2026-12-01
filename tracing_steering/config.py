# Shared constants for the blog layer-probe figure.
#
# Recreates the blog's Figure 2 — held-out ridge-probe R² for character count c, line
# width k and chars remaining k − c, on the residual stream after every block — for both
# models, with proper error bars (passage-level train/test resampling).
#
# Design (paper-grade):
#   * every English passage (data/english.txt, 256 proses) is greedily
#     word-wrapped at 3 widths, one drawn per width band (20-63 / 64-107 / 108-150), so
#     width coverage is uniform and decorrelated from content;
#   * a token is labeled iff it sits entirely on a line ≥ 2 (chars-since-newline defined)
#     and contains no newline; c = chars through the END of the token since the last
#     newline (offset-mapping exact, the repo convention); k = the document's nominal
#     wrap width; r = k − c;
#   * probes are plain ridge regressions on the raw residual stream (per-dim standardized
#     with train stats, y centered), α chosen on an inner passage-level validation split,
#     refit on the full train half, scored as held-out R²;
#   * error bars = mean ± 1 s.d. over N_SPLITS independent passage-level 50/50
#     train/test splits (passage-level: the same prose at another width can never leak
#     across the split).

from __future__ import annotations

from pathlib import Path

import numpy as np

# paths are relative to this directory (tracing_steering/)
REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "data"
DOCS_PATH = DATA_DIR / "docs.jsonl"
CACHE_ROOT = DATA_DIR / "cache"
FIG_ROOT = REPO / "figures"
SRC_TEXT = REPO / "data" / "english.txt"

SEED = 20260810

# ── documents ───────────────────────────────────────────────────────────────────
WIDTH_BANDS = [(20, 63), (64, 107), (108, 150)]   # one width sampled per band per passage

# ── targets ─────────────────────────────────────────────────────────────────────
R_MAX = 40            # solid chars-remaining series: tokens with k − c < R_MAX
TARGETS = ["count", "width", "rem", "rem_all"]

# ── probes ──────────────────────────────────────────────────────────────────────
N_SPLITS = 5          # independent passage-level 50/50 train/test splits (error bars)
TEST_FRAC = 0.5
VAL_FRAC = 0.2        # of train passages, held out for the ridge-α choice
ALPHAS = np.logspace(-1, 6, 15)

# ── cell-geometry figure (blog Figure 3: variance explained by grouping) ────────
CELL_WIDTHS = list(range(15, 151, 5))  # 28 widths → 2310 (k,c) cells, 1045 restricted
DOCS_CELLS_PATH = DATA_DIR / "docs_cells.jsonl"
N_GROUPS = 10          # disjoint passage groups; cell sums add → any half-sample of
N_HALVES = 5           # 5 groups is a half; error bars = ±1 s.d. over N_HALVES halves
CELL_FLOOR = 100       # min tokens per cell in every half (blog convention)
N_NULL = 1000          # null draws per (layer, grouping, half)
NULL_PCT = 99.0        # threshold percentile
BASIS_RANK = 384       # statistic computed in this rank basis of the cell row space
GROUPINGS = ["count", "width", "rem", "sanity"]   # c, k, k−c, k+c

# ── models ──────────────────────────────────────────────────────────────────────
MODELS = {
    "gemma": {"id": "google/gemma-2-9b", "label": "Gemma-2-9b", "n_layers": 42},
    "qwen":  {"id": "Qwen/Qwen3-8B-Base", "label": "Qwen3-8B-Base", "n_layers": 36},
}


def cache_dir(model_key: str) -> Path:
    return CACHE_ROOT / model_key


def cells_cache_dir(model_key: str) -> Path:
    return CACHE_ROOT / f"{model_key}-cells"


def fig_dir(model_key: str) -> Path:
    return FIG_ROOT / model_key
