# Shows the character-count tiling latents firing on a single document.
#
# What it does: takes the latent set, colors and tuning curves of the main tiling run
# (Gemma Scope SAE at layer 11 of gemma-2-9b, 16k latents, average L0 118, run
# width_16k_l0_118_c10to150w160), wraps one Project Gutenberg paragraph to a fixed line width
# (--doc-width, default 150; the first --n-lines lines are kept, default 20), runs gemma-2-9b
# and the SAE over it, and records the activation of every selected latent at every token.
# The paragraph is the first one (--doc-idx 0) in the seed-0 shuffled list of paragraphs with
# more than 50 words that is pure ASCII, has no word longer than the line width, and wraps to
# at least --n-lines lines. It is chosen by this script and is not taken from the documents
# of the tiling harvest.
#
# Blog figure:
#   figures/char-count-document-gemma-2-9b-width_16k_l0_118_c10to150w160-blog.html
#
# Inputs:
#   data/width_16k_l0_118_c10to150w160/gemma-2-9b-tiling.json   from tiling.py (not read with
#                                                               --skip-harvest)
#   google/gemma-2-9b, gemma-scope-9b-pt-res and agentlans/project-gutenberg-top100 from the
#   Hugging Face hub (not needed with --skip-harvest)
#   widgets/doc-tiling-panel.js
#
# Outputs:
#   data/document/gemma-2-9b-doc.json   tuning curves, document tokens, per-token activations
#   figures/char-count-document-gemma-2-9b-width_16k_l0_118_c10to150w160-blog.html
#
# Usage (from the repo root):
#   uv run sae_tiling/fig_document.py                  # GPU; one forward pass, under a minute
#                                                      # plus model loading
#   uv run sae_tiling/fig_document.py --skip-harvest   # CPU only, seconds: rebuild the HTML
#                                                      # from data/document/gemma-2-9b-doc.json
# --skip-harvest reloads the JSON written by an earlier run, sets its "highlight" field to
# --highlight, and rewrites the JSON and the HTML.

import argparse
import json
import random
import textwrap
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--doc-width", type=int, default=150, help="line width the document is wrapped to")
p.add_argument("--n-lines", type=int, default=20, help="number of lines shown")
p.add_argument("--doc-idx", type=int, default=0, help="which suitable paragraph to use (in shuffled order)")
p.add_argument("--highlight", type=int, default=14616, help="latent id auto-selected on load")
p.add_argument("--skip-harvest", action="store_true")
args = p.parse_args()

HERE = Path(__file__).resolve().parent
DEVICE = args.device
HF_NAME = "google/gemma-2-9b"
LAYER = 11                       # gemma-scope-9b-pt-res layer (resid_post)
SAE_RELEASE = "gemma-scope-9b-pt-res"
SAE_WIDTH = "16k"
L0 = 118
SAE_ID = f"layer_{LAYER}/width_{SAE_WIDTH}/average_l0_{L0}"
RUN = f"width_{SAE_WIDTH}_l0_{L0}_c10to150w160"   # the tiling run supplying the latent set

torch.set_grad_enabled(False)
random.seed(0)

out_dir = HERE / "data" / "document"
out_dir.mkdir(parents=True, exist_ok=True)
stem = HF_NAME.split("/")[-1]

if args.skip_harvest:
    data = json.loads((out_dir / f"{stem}-doc.json").read_text())
    data["highlight"] = args.highlight
    (out_dir / f"{stem}-doc.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"Loaded cached {out_dir / (stem + '-doc.json')} (highlight -> {args.highlight})")
else:
    # The latent set, colors, and tuning curves come straight from the tiling run.
    tiling_path = HERE / "data" / RUN / f"{stem}-tiling.json"
    tiling = json.loads(tiling_path.read_text())
    assert tiling["sae"] == SAE_ID
    latent_ids = [L["id"] for L in tiling["latents"]]
    print(f"{len(latent_ids)} latents from {tiling_path}")

    # Pick one Gutenberg paragraph that wraps to at least n_lines lines at doc_width.
    # Same corpus + shuffle seed as the tiling harvest; restricted to ASCII so every
    # character occupies exactly one monospace column in the figure.
    from datasets import load_dataset
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paragraphs = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.shuffle(paragraphs)

    doc = None
    suitable = 0
    for text in paragraphs:
        if not text.isascii() or max(len(w) for w in text.split()) > args.doc_width:
            continue
        lines = textwrap.wrap(text, width=args.doc_width)
        if len(lines) >= args.n_lines:
            if suitable == args.doc_idx:
                doc = "\n".join(lines[: args.n_lines]) + "\n"
                break
            suitable += 1
    assert doc is not None, f"no suitable paragraph at --doc-idx {args.doc_idx}"
    print(doc)

    # Run the model + SAE over the document and grab the selected latents' activations.
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from nnsight import LanguageModel
    from sae_lens import SAE

    sae = SAE.from_pretrained(SAE_RELEASE, SAE_ID, device=DEVICE)
    sae.eval()

    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(HF_NAME, device_map={"": DEVICE}, dtype=torch.bfloat16)
    hf_model.eval()
    model = LanguageModel(hf_model, tokenizer=tokenizer)

    token_ids = tokenizer.encode(doc, add_special_tokens=True)
    with model.trace(torch.tensor([token_ids], device=DEVICE)):
        acts = model.model.layers[LAYER].output[0].detach().save()
    acts = acts.reshape(-1, sae.cfg.d_in)
    latents = sae.encode(acts.float())[:, latent_ids].cpu().numpy()   # (T, n_latents)
    print(f"{len(token_ids)} tokens ({int((latents > 0).sum())} latent firings among selected latents)")

    # Per-token character count since line start (BOS at index 0 is dropped from the
    # figure). Count is measured at the *end* of each token — characters up to and
    # including it — matching the tiling harvest; a token containing a newline resets
    # the count to whatever follows its last newline.
    tokens = [tokenizer.decode([tid]) for tid in token_ids[1:]]
    token_counts = []
    char_count = 0
    for decoded in tokens:
        if "\n" in decoded:
            char_count = len(decoded.rsplit("\n", 1)[1])
        else:
            char_count += len(decoded)
        token_counts.append(char_count)

    # Sparse per-latent firings on the document: [token index, activation] pairs.
    fires = []
    for j in range(len(latent_ids)):
        a = latents[1:, j]   # aligned with the BOS-stripped token list
        fires.append([[int(t), round(float(a[t]), 2)] for t in a.nonzero()[0]])

    data = {
        "model": HF_NAME, "layer": LAYER, "sae": SAE_ID,
        "doc_width": args.doc_width, "highlight": args.highlight,
        "char_counts": tiling["char_counts"],
        "tokens": tokens,
        "token_counts": token_counts,
        "latents": [{
            "id": L["id"], "color": L["color"], "p": L["p"],
            "nmi": L["nmi"], "preferred": L["preferred"],
            "fires": fires[j],
        } for j, L in enumerate(tiling["latents"])],
    }
    with open(out_dir / f"{stem}-doc.json", "w") as f:
        json.dump(data, f, separators=(",", ":"))

# ---- self-contained figure: widget source and data inline in one HTML file. The figure is
# embedded in the blog as an iframe that is sized to the content height, so the page itself
# must never scroll. minFontSize 0 lets the text shrink below 7px when the column is narrow
# (otherwise the document overflows the frame width), and overflow:hidden guards against
# subpixel overflow.
panel_js = (HERE / "widgets" / "doc-tiling-panel.js").read_text()
data_json = json.dumps(data, separators=(",", ":"))
assert "</script" not in panel_js and "</script" not in data_json
blog_name = f"char-count-document-{stem}-{RUN}-blog.html"
BLOG_HTML = f"""<!doctype html><meta charset="utf-8">
<style>html,body{{margin:0;overflow:hidden}}</style>
<figure id="fig" style="max-width:1100px;margin:0 auto"></figure>
<script type="module">
{panel_js}
mount(document.getElementById("fig"), {{ data: {data_json}, minFontSize: 0 }});
</script>
"""
(HERE / "figures").mkdir(exist_ok=True)
(HERE / "figures" / blog_name).write_text(BLOG_HTML)
print(f"Wrote {out_dir / (stem + '-doc.json')} and {HERE / 'figures' / blog_name}")
