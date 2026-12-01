# Build the cell-geometry documents: every passage wrapped at every grid width.
#
# k = 15, 20, ..., 150 (28 widths) × 256 passages → 7168 docs, so every (k, c) cell of
# the (width, count) grid is populated by every passage.
#
# Usage (from the repo root):  uv run tracing_steering/build_cell_documents.py

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import read_examples, wrap_word  # noqa: E402
from config import CELL_WIDTHS, DATA_DIR, DOCS_CELLS_PATH, SRC_TEXT  # noqa: E402


def main():
    proses = read_examples(SRC_TEXT)
    docs = []
    for pi, prose in enumerate(proses):
        for K in CELL_WIDTHS:
            text = wrap_word(prose, K)
            docs.append({"doc_id": len(docs), "passage": pi, "K": K, "text": text,
                         "n_lines": text.count("\n") + 1})

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DOCS_CELLS_PATH, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    ch = np.array([len(d["text"]) for d in docs])
    print(f"built {len(docs)} docs ({len(proses)} passages × {len(CELL_WIDTHS)} widths) "
          f"→ {DOCS_CELLS_PATH}  (median {int(np.median(ch))} chars/doc)")


if __name__ == "__main__":
    main()
