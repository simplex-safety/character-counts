# Single-GPU worker that accumulates co-activation statistics of Gemma Scope SAE latents
# for gemma-2-9b over one shard of monology/pile-uncopyrighted. run_shards.py launches
# one worker per GPU; merge.py sums the workers' outputs.
#
# Produces (after merge.py) the 1B-token co-activation statistics behind the PMI, NPMI,
# Jaccard and mean-field Ising edge weights of figures/leiden-core-3Medges-1000M-main.png,
# and the per-latent top-document lists used by hex_periodic.
#
# For each SAE in --sae-specs (default: layer 11, width 16k, average L0 118) it
# accumulates over the shard's valid tokens:
#   - cooccurrence_counts:  (16384, 16384) same-token binary co-firing counts
#   - latent_firing_counts: (16384,) number of tokens where each latent fires (> 0)
#   - activation_sums / activation_sumsq: (16384,) float64, for mean/std when firing
#   - l0_histogram: (4096,) distribution of per-token L0
#   - top_docs: the 50 documents with the most firing tokens per latent (doc ids only;
#     firing patterns can be recomputed later by re-streaming the shard to that index)
#
# Setup as implemented: documents are tokenized individually (BOS prepended) and
# truncated to --seq-len tokens. The model runs in bfloat16, truncated to the blocks up
# to the highest hooked layer; the hook is on the output of block `layer`. The SAE is
# also cast to bfloat16. Padding and all special tokens (including BOS) are excluded.
# A latent fires at a token if its activation is > 0. Co-occurrence is same-token binary
# co-firing.
#
# Checkpoints are cumulative snapshots written when this shard's valid-token count
# crosses (global target / num_shards) for each target in --checkpoints, into:
#   results/<shard-subdir>/rank_{rank}/layer_{L:02d}_l0_{X}/ckpt_{label}/
#
# Document ids are the index of the raw document in dataset.shard(num_shards, rank)
# streaming order (empty docs count too), with the dataset pinned to the revision
# current at run time and recorded in the metadata, so ids are reproducible.
#
# Inputs: none (model, SAE and dataset are downloaded from the Hugging Face hub).
# Outputs: sae_clustering/cooccurrence/results/<shard-subdir>/rank_{rank}/...
#
# Usage (one process per GPU, launched by run_shards.py; run from the repo root):
#   uv run sae_clustering/cooccurrence/harvest.py --rank 0 --num-shards 4 --device cuda:0
#
# Needs a GPU. The statistics in results/ come from a run on 4 GPUs that accumulated 22
# SAEs (layers 8-18) in the same pass and took 7.7 hours per GPU for 250M tokens each;
# a single SAE needs fewer blocks and one encode per batch, so it is faster than that.

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from sae_lens import SAE
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--rank", type=int, required=True)
p.add_argument("--num-shards", type=int, default=4)
p.add_argument("--device", default="cuda:0")
p.add_argument("--seq-len", type=int, default=1024)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--checkpoints", type=int, nargs="+",
               default=[1_000_000, 10_000_000, 100_000_000, 1_000_000_000],
               help="global valid-token targets; this shard checkpoints at target/num_shards")
p.add_argument("--sae-specs", nargs="+", default=["11:118"], metavar="LAYER:L0",
               help="gemma-scope width_16k SAEs to accumulate, e.g. --sae-specs 11:118 11:60")
p.add_argument("--shard-subdir", default="shards",
               help="subdirectory of results/ for per-rank partials (use a fresh one per run "
                    "so merge.py never mixes runs with different shard counts)")
p.add_argument("--top-docs", type=int, default=50)
args = p.parse_args()

HERE = Path(__file__).resolve().parent
HF_NAME = "google/gemma-2-9b"
SAE_RELEASE = "gemma-scope-9b-pt-res"
sae_specs = sorted(tuple(map(int, s.split(":"))) for s in args.sae_specs)
LAYERS = sorted({layer for layer, _ in sae_specs})
DOC_BUFFER = 16 * args.batch_size  # docs buffered and length-sorted to reduce padding waste

DEVICE = args.device
DTYPE = torch.bfloat16
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision("high")  # TF32 matmuls (exact for 0/1 count GEMMs)

out_root = HERE / "results" / args.shard_subdir / f"rank_{args.rank}"
out_root.mkdir(parents=True, exist_ok=True)

# Per-shard checkpoint milestones (valid tokens on this shard), labeled by global target
def label(t):
    return f"{t // 1_000_000}M" if t >= 1_000_000 else f"{t // 1000}k"
milestones = sorted((t // args.num_shards, label(t)) for t in args.checkpoints)

# ── Model (truncated: we only need residual streams through the highest hooked layer) ──

tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(HF_NAME, dtype=DTYPE, device_map={"": DEVICE})
model.eval()
# The blocks above the highest hooked layer and the lm_head are irrelevant for the
# hooks: drop the upper blocks and call model.model directly so no logits are computed.
model.model.layers = torch.nn.ModuleList(model.model.layers[: max(LAYERS) + 1])
torch.cuda.empty_cache()
base = model.model

captured = {}
for layer in LAYERS:
    def make_hook(L):
        def hook_fn(module, inputs, output):
            captured[L] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook_fn
    base.layers[layer].register_forward_hook(make_hook(layer))

# ── SAEs and accumulators ───────────────────────────────────────────────────────

saes, acc = {}, {}
for layer, l0 in sae_specs:
    sae_id = f"layer_{layer}/width_16k/average_l0_{l0}"
    print(f"loading SAE {sae_id}", flush=True)
    sae = SAE.from_pretrained(SAE_RELEASE, sae_id, device=DEVICE).to(DTYPE)
    sae.eval()
    saes[(layer, l0)] = sae
n_latents = saes[sae_specs[0]].cfg.d_sae
assert n_latents == 16384

for spec in sae_specs:
    acc[spec] = {
        "cooc": torch.zeros((n_latents, n_latents), dtype=torch.int32, device=DEVICE),
        "firing": torch.zeros(n_latents, dtype=torch.int64, device=DEVICE),
        "act_sum": torch.zeros(n_latents, dtype=torch.float64, device=DEVICE),
        "act_sumsq": torch.zeros(n_latents, dtype=torch.float64, device=DEVICE),
        "l0_hist": torch.zeros(4096, dtype=torch.int64, device=DEVICE),
        "top_vals": torch.zeros((n_latents, args.top_docs), dtype=torch.int32, device=DEVICE),
        "top_ids": torch.full((n_latents, args.top_docs), -1, dtype=torch.int64, device=DEVICE),
    }
print(f"{len(sae_specs)} SAEs loaded; accumulators ~{len(sae_specs) * n_latents**2 * 4 / 1e9:.1f} GB", flush=True)

# ── Corpus (pinned revision so doc ids are reproducible) ───────────────────────

dataset_sha = HfApi().dataset_info("monology/pile-uncopyrighted").sha
dataset = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True,
                       revision=dataset_sha)
dataset = dataset.shard(num_shards=args.num_shards, index=args.rank)
print(f"rank {args.rank}/{args.num_shards}, dataset revision {dataset_sha}", flush=True)

special_ids = torch.tensor(sorted(set(tokenizer.all_special_ids)), device=DEVICE)

def save_checkpoint(label, n_valid_tokens, n_docs_processed, last_doc_idx):
    t0 = time.time()
    for (layer, l0), a in acc.items():
        ckpt_dir = out_root / f"layer_{layer:02d}_l0_{l0}" / f"ckpt_{label}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cooc = a["cooc"].cpu().numpy().astype(np.uint32)
        firing = a["firing"].cpu().numpy()
        assert (np.diag(cooc) == firing).all(), "cooc diagonal != firing counts"
        np.fill_diagonal(cooc, 0)  # the diagonal is stored separately as latent_firing_counts
        np.save(ckpt_dir / "cooccurrence_counts.npy", cooc)
        np.save(ckpt_dir / "latent_firing_counts.npy", firing.astype(np.uint32))
        np.save(ckpt_dir / "activation_sums.npy", a["act_sum"].cpu().numpy())
        np.save(ckpt_dir / "activation_sumsq.npy", a["act_sumsq"].cpu().numpy())
        np.save(ckpt_dir / "l0_histogram.npy", a["l0_hist"].cpu().numpy())
        np.savez(ckpt_dir / "top_docs.npz",
                 doc_ids=a["top_ids"].cpu().numpy(),
                 fire_counts=a["top_vals"].cpu().numpy())
        with open(ckpt_dir / "meta.json", "w") as f:
            json.dump({
                "model": HF_NAME, "sae_release": SAE_RELEASE,
                "sae_id": f"layer_{layer}/width_16k/average_l0_{l0}",
                "rank": args.rank, "num_shards": args.num_shards,
                "n_valid_tokens": n_valid_tokens, "n_docs_processed": n_docs_processed,
                "last_doc_idx": last_doc_idx,
                "seq_len": args.seq_len, "batch_size": args.batch_size,
                "dataset": "monology/pile-uncopyrighted", "dataset_split": "train",
                "dataset_revision": dataset_sha,
                "cooccurrence": "same-token binary co-firing (latent > 0), diagonal zeroed",
                "doc_id": "index into dataset.shard(num_shards, rank) streaming order, "
                          "empty docs counted; docs truncated to seq_len tokens",
                "note_top_docs": "entries with fire_counts == 0 are unused slots (doc_ids -1 or arbitrary)",
            }, f, indent=2)
    print(f"checkpoint {label}: {n_valid_tokens:,} valid tokens, saved in {time.time()-t0:.0f}s", flush=True)

# ── Main loop ──────────────────────────────────────────────────────────────────

n_valid_tokens = 0
n_docs_processed = 0
next_milestone = 0
buffer = []  # (doc_idx, text)
t_start = time.time()
t_log = t_start
done = False

doc_stream = enumerate(dataset)
while not done:
    # Fill a buffer of docs, then length-sort so batches have similar lengths
    buffer.clear()
    for doc_idx, doc in doc_stream:
        text = doc["text"]
        if text and text.strip():
            buffer.append((doc_idx, text))
        if len(buffer) >= DOC_BUFFER:
            break
    if not buffer:
        print("corpus shard exhausted", flush=True)
        break
    buffer.sort(key=lambda x: len(x[1]))

    for start in range(0, len(buffer), args.batch_size):
        batch = buffer[start:start + args.batch_size]
        doc_ids = torch.tensor([d for d, _ in batch], dtype=torch.int64, device=DEVICE)
        tokens = tokenizer([t for _, t in batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=args.seq_len)
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)
        B, S = input_ids.shape

        valid = attention_mask.bool() & ~torch.isin(input_ids, special_ids)  # (B, S)
        base(input_ids=input_ids, attention_mask=attention_mask)

        for (layer, l0), a in acc.items():
            latents = saes[(layer, l0)].encode(captured[layer])   # (B, S, 16k) bf16
            latents = latents.float().masked_fill(~valid.unsqueeze(-1), 0.0)  # zero specials/padding
            flat = latents.reshape(-1, n_latents)                 # (B*S, 16k) f32

            a["act_sum"] += flat.sum(0).double()
            a["act_sumsq"] += flat.square().sum(0).double()

            binary = (flat > 0).float()                           # (B*S, 16k)
            a["firing"] += binary.sum(0).to(torch.int64)
            a["cooc"] += (binary.T @ binary).to(torch.int32)      # TF32, exact integer counts

            l0_per_tok = binary.sum(1).to(torch.int64)
            a["l0_hist"] += torch.bincount(
                l0_per_tok[valid.reshape(-1)].clamp(max=4095), minlength=4096)

            # top docs by number of firing tokens
            doc_counts = binary.reshape(B, S, n_latents).sum(1).T.to(torch.int32)  # (16k, B)
            vals_cat = torch.cat([a["top_vals"], doc_counts], dim=1)
            ids_cat = torch.cat([a["top_ids"], doc_ids.unsqueeze(0).expand(n_latents, B)], dim=1)
            a["top_vals"], idx = vals_cat.topk(args.top_docs, dim=1)
            a["top_ids"] = ids_cat.gather(1, idx)

        n_valid_tokens += int(valid.sum().item())
        n_docs_processed += B

        if time.time() - t_log > 60:
            rate = n_valid_tokens / (time.time() - t_start)
            print(f"{n_valid_tokens:,} valid tokens, {n_docs_processed:,} docs, "
                  f"{rate:,.0f} tok/s (shard), ETA to final milestone "
                  f"{(milestones[-1][0] - n_valid_tokens) / rate / 3600:.1f} h", flush=True)
            t_log = time.time()

        while next_milestone < len(milestones) and n_valid_tokens >= milestones[next_milestone][0]:
            save_checkpoint(milestones[next_milestone][1], n_valid_tokens,
                            n_docs_processed, int(doc_ids.max().item()))
            next_milestone += 1
            if next_milestone == len(milestones):
                done = True
        if done:
            break

print(f"done: {n_valid_tokens:,} valid tokens, {n_docs_processed:,} docs, "
      f"{(time.time()-t_start)/3600:.2f} h", flush=True)
