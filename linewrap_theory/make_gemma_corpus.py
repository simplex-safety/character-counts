# The prose corpus of the Gemma-2-9B (c, w) harvests (harvest_gemma_cw.py, harvest_gemma_raw.py): paragraphs
# of the Hugging Face dataset agentlans/project-gutenberg-top100 (en, train) with more than 50 words, shuffled
# once with random.seed(0). For each width W = --min-width..--max-width (20-145), the paragraphs are scanned in
# that order, and the first --docs-per-width that have no word longer than W and that textwrap.wrap (default
# options) splits into at least --lines-per-doc lines are wrapped at W and cut to their first --lines-per-doc
# lines, each line followed by a newline. A paragraph can be used at many widths but at most once per width.
# The scan order is fixed, so a smaller --docs-per-width gives the first documents of a larger one.
#
# Blog figure built from the output: figure 23 (fig_gemma_frames.py); figure 25 reads the published arrays
# of a rerun on the same documents (README, "Gemma-2-9B").
#
# Inputs: none (the dataset is downloaded from the Hugging Face hub).
# Output: data/gemma_corpus/width_020.txt ... width_145.txt, documents separated by "\n\n=====\n\n".
#
# Usage (from the repo root), as run for the figures:
#   uv run linewrap_theory/make_gemma_corpus.py --docs-per-width 2000 --lines-per-doc 8
# CPU; runtime not recorded.

import argparse
import random
import textwrap
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate per-width prose datasets (fine sweep)")
    parser.add_argument("--output-dir", default="linewrap_theory/data/gemma_corpus/")
    parser.add_argument("--min-width", type=int, default=20)
    parser.add_argument("--max-width", type=int, default=145)
    parser.add_argument("--docs-per-width", type=int, default=300)
    parser.add_argument("--lines-per-doc", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    widths = list(range(args.min_width, args.max_width + 1))
    print(f"Widths: {widths[0]} to {widths[-1]} (step 1, {len(widths)} widths)")
    print(f"Docs per width: {args.docs_per_width}")
    print(f"Lines per doc: {args.lines_per_doc}")
    print(f"Target total documents: {len(widths) * args.docs_per_width}")

    print("\nLoading agentlans/project-gutenberg-top100 (en, train)...")
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    print(f"  {len(paragraphs)} paragraphs with >50 words")

    random.seed(args.seed)
    random.shuffle(paragraphs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # For each width, scan all paragraphs and pick the first docs_per_width
    # that satisfy the constraints. Paragraphs may be reused across widths
    # (different widths produce different wrap points / line content).
    total_written = 0
    shortfalls = []
    for width in tqdm(widths):
        docs = []
        for para in paragraphs:
            if any(len(w) > width for w in para.split()):
                continue
            lines = textwrap.wrap(para, width=width)
            if len(lines) >= args.lines_per_doc:
                docs.append("\n".join(lines[:args.lines_per_doc]) + "\n")
                if len(docs) >= args.docs_per_width:
                    break

        output_file = output_dir / f"width_{width:03d}.txt"
        output_file.write_text("\n\n=====\n\n".join(docs), encoding="utf-8")
        total_written += len(docs)
        if len(docs) < args.docs_per_width:
            shortfalls.append((width, len(docs)))

    if shortfalls:
        print("\nShortfalls (pool too small to reach docs-per-width):")
        for width, n in shortfalls:
            print(f"  Width {width:3d}: {n}/{args.docs_per_width} docs")

    print(f"\nWrote {total_written} documents across {len(widths)} width files into {output_dir}")
