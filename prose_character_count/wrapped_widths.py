# Three example documents wrapped to line widths 20 / 40 / 60, with Gemma-2-9B token
# boundaries, per-token character counts and newline probabilities.
#
# What it does: builds one document per panel, tokenizes it with the google/gemma-2-9b
# tokenizer, and records for every token (BOS dropped) its text, its character count
# since the start of the line (measured at the end of the token; a token containing a
# newline resets the count to whatever follows its last newline), and the probability
# the model assigned to a newline at that token's own position given the context before
# it (softmax mass summed over every vocabulary token whose decode contains "\n").
# Prose documents (default) are Project Gutenberg paragraphs from the same dataset,
# word-count filter and shuffle seed as the centroid harvests, restricted to ASCII,
# wrapped with textwrap and truncated to 16 lines. --hex uses random hex strings
# instead: 16 lines of exactly `width` characters, lower / UPPER / lower case across the
# three panels. The widget shows the three panels side by side; a slider highlights all
# tokens with a given character count and a checkbox tints tokens by newline probability.
#
# Blog figures: the two wrapped-document widgets,
#   figures/wrapped-widths-gemma-2-9b-w20-40-60.html       (prose)
#   figures/wrapped-widths-gemma-2-9b-hex-w20-40-60.html   (--hex)
#
# Inputs: model google/gemma-2-9b from the Hugging Face hub; for prose, dataset
#   agentlans/project-gutenberg-top100; widgets/wrapped-widths-panel.js (inlined).
# Outputs (tag = "-hex" with --hex, "" otherwise):
#   data/gemma-2-9b-wrapped<tag>.json   per-panel tokens, character counts, newline probs
#   figures/wrapped-widths-gemma-2-9b<tag>-w20-40-60.html   self-contained figure
#
# Usage (from the repo root):
#   uv run prose_character_count/wrapped_widths.py --device cuda:0
#   uv run prose_character_count/wrapped_widths.py --device cuda:0 --hex
#   uv run prose_character_count/wrapped_widths.py --doc-idx 1 0 2   # try other documents
#   uv run prose_character_count/wrapped_widths.py --skip-harvest    # rebuild HTML from cached JSON
#   uv run prose_character_count/wrapped_widths.py --skip-harvest --hex
#
# GPU: one GPU (default device cuda:0) for three forward passes, one per document; the
# run time is dominated by loading the model. --skip-harvest needs no GPU.

import argparse
import json
import random
import textwrap
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--widths", type=int, nargs=3, default=[20, 40, 60])
p.add_argument("--n-lines", type=int, default=16, help="lines shown per panel")
p.add_argument("--doc-idx", type=int, nargs=3, default=[3, 2, 1],
               help="per panel: which suitable paragraph to use (in shuffled order); "
               "defaults picked to dodge blemished candidates — a Gutenberg footnote "
               "marker ('for him.17'), verse, and a garbled transcription ('come off "
               "very well ill suffering no harm') — giving the Gradgrind (Hard Times), "
               "Dostoevsky (Crime and Punishment), and Gulliver pocket-inventory docs")
p.add_argument("--hex", action="store_true",
               help="random hex-string documents (lower/UPPER/lower) instead of prose")
p.add_argument("--device", default="cuda:0")
p.add_argument("--skip-harvest", action="store_true")
args = p.parse_args()

HF_NAME = "google/gemma-2-9b"
MODEL_LABEL = "Gemma-2-9B"
random.seed(0)

HERE = Path(__file__).resolve().parent
stem = HF_NAME.split("/")[-1]
TAG = "-hex" if args.hex else ""
json_path = HERE / "data" / f"{stem}-wrapped{TAG}.json"

if args.skip_harvest:
    data = json.loads(json_path.read_text())
    print(f"Loaded cached {json_path}")
else:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)

    # ---- one document per panel ----
    if args.hex:
        # Random hex strings: every line is exactly `width` characters, so the
        # wrap is trivially exact. Case alternates lower / UPPER / lower.
        docs = []
        for width, case in zip(args.widths, ["lower", "upper", "lower"]):
            lines = ["".join(random.choice("0123456789abcdef") for _ in range(width))
                     for _ in range(args.n_lines)]
            doc = "\n".join(lines) + "\n"
            if case == "upper":
                doc = doc.upper()
            docs.append(doc)
            print(f"width {width}: {case}case hex")
    else:
        # Same corpus + shuffle seed as the harvest figures; restricted to ASCII
        # so every character occupies exactly one monospace column. Each document
        # wraps to at least n_lines lines at its width (truncated to n_lines so
        # the panels have equal height), has no word longer than the width
        # (textwrap would split it), and is distinct across panels.
        from datasets import load_dataset
        ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
        paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
        random.shuffle(paragraphs)

        docs, used = [], set()
        for width, want_idx in zip(args.widths, args.doc_idx):
            doc, suitable = None, 0
            for i, text in enumerate(paragraphs):
                if i in used or not text.isascii() or max(len(w) for w in text.split()) > width:
                    continue
                lines = textwrap.wrap(text, width=width)
                if len(lines) >= args.n_lines:
                    if suitable == want_idx:
                        doc = "\n".join(lines[: args.n_lines]) + "\n"
                        used.add(i)
                        break
                    suitable += 1
            assert doc is not None, f"no suitable paragraph for width {width} at doc-idx {want_idx}"
            docs.append(doc)

    # ---- model + newline token set (any token whose decode contains "\n"),
    # matching the harvests' definition ----
    model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": args.device}, dtype=torch.bfloat16)
    model.eval()
    newline_ids = [tid for s, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])]
    newline_ids_t = torch.tensor(newline_ids, device=args.device)
    print(f"{len(newline_ids)} newline token ids")

    panels = []
    for width, doc in zip(args.widths, docs):
        token_ids = tokenizer.encode(doc, add_special_tokens=True)

        # Per-token character count since line start (BOS at index 0 is dropped
        # from the figure). Count is measured at the *end* of each token —
        # characters up to and including it — matching the harvests; a token
        # containing a newline resets the count to whatever follows its last newline.
        tokens = [tokenizer.decode([tid]) for tid in token_ids[1:]]
        token_counts = []
        char_count = 0
        for decoded in tokens:
            if "\n" in decoded:
                char_count = len(decoded.rsplit("\n", 1)[1])
            else:
                char_count += len(decoded)
            token_counts.append(char_count)

        # p(this token is a newline): the probability the model assigned to a
        # newline AT each displayed token's own position, given the context
        # before it. Logits at sequence position i predict token i+1, and
        # displayed token t sits at sequence position t+1, so its prob comes
        # from logits row t. On a ↵ token this is the model's probability for
        # the break that actually occurred; on a text token it is how much the
        # model expected a break there instead.
        logits = model(torch.tensor([token_ids], device=args.device)).logits[0]
        probs = torch.softmax(logits.float(), dim=-1)
        nl_p = probs[:, newline_ids_t].sum(-1)
        nl_probs = [round(float(nl_p[t]), 4) for t in range(len(tokens))]

        panels.append({"width": width, "tokens": tokens,
                       "token_counts": token_counts, "nl_probs": nl_probs})
        print(f"width {width}: {len(tokens)} tokens over {args.n_lines} lines, "
              f"max p(newline) = {max(nl_probs):.3f}")

    data = {"model": HF_NAME, "panels": panels}

# display name for the newline-prob toggle (the blog spelling, not the HF id);
# set outside the harvest branch so --skip-harvest rebuilds pick it up too
data["model_label"] = MODEL_LABEL
with open(json_path, "w") as f:
    json.dump(data, f, separators=(",", ":"))

# ---- the self-contained figure: widget source and data spliced inline, so the HTML
# works where fetch() is blocked.
panel_js = (HERE / "widgets" / "wrapped-widths-panel.js").read_text()

# Commit Mono from the fontsource CSS; the widget's font stack falls back to system
# mono if it does not load.
FONT_LINK = '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@fontsource/commit-mono@5.3.0/index.css">'

# body/figure margins are zeroed so an embed has no dead space below the figure.
figure_path = HERE / "figures" / f"wrapped-widths-{stem}{TAG}-w{'-'.join(str(w) for w in args.widths)}.html"
data_json = json.dumps(data, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in data_json
FIGURE_HTML = f"""<!doctype html><meta charset="utf-8">
{FONT_LINK}
<style>body{{margin:0}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json} }});
</script>
"""
figure_path.write_text(FIGURE_HTML)
wrote = ("" if args.skip_harvest else f"data/{json_path.name}, ") + f"figures/{figure_path.name}"
print(f"Wrote {wrote} in {HERE}")
