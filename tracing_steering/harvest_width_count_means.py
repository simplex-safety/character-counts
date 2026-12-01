# Width-conditioned per-count mean activations mu(c | W) of Gemma-2-9B on the English prose.
#
# For every width W, every passage of data/english.txt is greedily word-wrapped at W, and the
# residual stream after each block in --layers is averaged over the tokens with each character count c
# (the first three lines skipped; labels by common.char_counts_from_offsets). The width-agnostic
# centroid mu-bar(c) of the steering experiment is the token-weighted average of these means over
# widths, so one collection serves both. Also the model loader (load_model_generic) used by every
# harvest and run script here.
#
# Saves <out-root>/<cond>/W{W}.pt =
#   {condition, width, layers, k_values, mean_acts {L: [K, d] fp32}, counts [K]}.
#
# Usage (from the repo root; the defaults are the ones the steering experiment used):
#   uv run tracing_steering/harvest_width_count_means.py --gpu 0
# GPU, about two minutes.

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

sys.path.insert(0, str(Path(__file__).parent))

REPO = Path(__file__).resolve().parent
DATA_DIR = "data"
KMAX = 160
SKIP_LINES = 3


def parse_layers(s):
    if "-" in s and "," not in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def load_model_generic(model_id, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    torch.set_num_threads(8)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}).eval()
    return model, tok


def collect_condition(model, tok, cond, widths, layers, out_root, data_dir=DATA_DIR,
                      max_tokens=512, bs=16):
    import torch
    from common import CONDITION_META, char_counts_from_offsets, read_examples, wrap_text
    device = "cuda"
    d = model.config.hidden_size
    proses = read_examples(REPO / data_dir / f"{cond}.txt")
    out_dir = Path(out_root) / cond
    out_dir.mkdir(parents=True, exist_ok=True)
    for W in widths:
        seqs = [wrap_text(p, W, CONDITION_META[cond]["wrap"]) for p in proses]
        seqs = [s for s in seqs if s.strip() and "\n" in s]
        sums = {L: torch.zeros(KMAX + 1, d, device=device) for L in layers}
        counts = torch.zeros(KMAX + 1, device=device)
        for st in range(0, len(seqs), bs):
            chunk = seqs[st:st + bs]
            ids_l, lab_l = [], []
            for s in chunk:
                enc = tok(s, return_offsets_mapping=True, truncation=True, max_length=max_tokens)
                ids_l.append(enc["input_ids"])
                lab_l.append(char_counts_from_offsets(s, enc["offset_mapping"], KMAX,
                                                      skip_lines=SKIP_LINES))
            ml = max(len(x) for x in ids_l)
            ids = torch.full((len(ids_l), ml), tok.pad_token_id, dtype=torch.long)
            attn = torch.zeros((len(ids_l), ml), dtype=torch.long)
            lab = torch.full((len(ids_l), ml), -1, dtype=torch.long)
            for i, (x, y) in enumerate(zip(ids_l, lab_l)):
                ids[i, :len(x)] = torch.tensor(x); attn[i, :len(x)] = 1
                lab[i, :len(y)] = torch.tensor(y)
            with torch.no_grad():
                hs = model(input_ids=ids.to(device), attention_mask=attn.to(device),
                           output_hidden_states=True).hidden_states
            lab_d = lab.to(device).reshape(-1)
            valid = lab_d >= 0
            kv = lab_d[valid]
            counts += torch.bincount(kv, minlength=KMAX + 1).float()
            for L in layers:
                h = hs[L + 1].reshape(-1, d).float()[valid]
                sums[L].index_add_(0, kv, h)
        ks = torch.nonzero(counts > 0).squeeze(1)
        means = {int(L): (sums[L][ks] / counts[ks].unsqueeze(1)).cpu() for L in layers}
        torch.save({"condition": cond, "width": W, "layers": layers,
                    "k_values": ks.cpu().tolist(),
                    "mean_acts": means, "counts": counts[ks].cpu().tolist()},
                   out_dir / f"W{W}.pt")
        print(f"[{cond}] W{W}: {len(ks)} counts (k {ks.min().item()}..{ks.max().item()}), "
              f"{int(counts.sum().item())} positions", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--model-id", default="google/gemma-2-9b")
    ap.add_argument("--out-root", default=str(REPO / "data" / "cache" / "gemma-2-9b" / "width_count_means"))
    ap.add_argument("--conditions", default="english")
    ap.add_argument("--widths", default="20,30,40,50,60,70,80,90,100,110,120,130,140,150")
    ap.add_argument("--layers", default="0-20")
    ap.add_argument("--data-dir", default=DATA_DIR, help="dir holding <cond>.txt (default %(default)s)")
    args = ap.parse_args()
    model, tok = load_model_generic(args.model_id, args.gpu)
    print(f"model {args.model_id} loaded gpu {args.gpu}", flush=True)
    widths = [int(w) for w in args.widths.split(",")]
    layers = parse_layers(args.layers)
    for cond in args.conditions.split(","):
        collect_condition(model, tok, cond, widths, layers, args.out_root, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
