# Inverse Ising couplings for gemma-2-9b SAE latents via L1 pseudolikelihood: the
# estimator in the released code of Bhalla et al. 2026 ("Do SAEs capture concept
# manifolds?", arXiv:2604.28119), replicating compute_ising() from
# github.com/goodfire-ai/sae-manifold (unsupervised_clustering.py). This differs from
# sweep.py's "ising" weight, which uses mean-field inversion of the pairwise covariance
# (the co-activation harvest stores only pairwise counts, which is not enough for
# pseudolikelihood).
#
# Produces the couplings behind the appendix numbers for the pseudolikelihood estimator
# (peak IoU 0.52 at alpha = 0.01 and 0.68 at alpha = 100, after sweep.py --metric plm).
#
# Phase 1 (GPU, skipped if the codes file already exists): stream
# monology/pile-uncopyrighted (unsharded, from its start, revision pinned at run time
# and recorded) through gemma-2-9b in bfloat16 truncated at --layer, encode the output
# of block --layer with the gemma-scope width-16k SAE (also bfloat16), and store every
# valid token's binary firing pattern (latent > 0) as a sparse CSR matrix, stopping
# after --n-tokens valid tokens. Tokenization conventions match cooccurrence/harvest.py:
# docs tokenized individually, truncated to --seq-len, BOS/special/padding excluded, doc
# buffer length-sorted to reduce padding waste.
#
# Phase 2 (CPU): on --fit-tokens rows sampled without replacement from the harvested
# rows (seed 42), fit one L1-regularized logistic regression per active latent
# (0 < firing rate < 1), regressing its {0,1} indicator on all other latents' indicators
# (sklearn liblinear, C = 1/alpha, tol 1e-4, random_state 42, as in the reference code),
# then convert to the ±1 spin convention (J_ij = b_ij / 4,
# h_i = (a_i + Σ_j b_ij / 2) / 2), symmetrize J, and save it sparse for
# sweep.py --metric plm.
#
# Inputs: none (model, SAE and dataset are downloaded from the Hugging Face hub).
# Outputs, in sae_clustering/data/plm/:
#   codes_layer11_l0118_2M.npz and .json                 phase 1
#   J_layer11_l0118_fit500k_alpha{alpha}.npz and .json   couplings (scipy sparse CSR)
#   J_layer11_l0118_fit500k_alpha{alpha}_fields.npy      fields h
#
# Usage (run from the repo root):
#   uv run sae_clustering/plm_ising.py --device cuda:0     # alpha 0.01
#   uv run sae_clustering/plm_ising.py --alpha 100         # refit from the cached codes
#
# Phase 1 needs a GPU and took under a minute after model load. Phase 2 on 80 CPU
# workers took 2,094 minutes at alpha = 0.01 and 135 minutes at alpha = 100.

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda:0")
p.add_argument("--layer", type=int, default=11)
p.add_argument("--l0", type=int, default=118)
p.add_argument("--n-tokens", type=int, default=2_000_000,
               help="valid tokens to harvest (codes are cached for later refits)")
p.add_argument("--fit-tokens", type=int, default=500_000,
               help="rows subsampled from the harvest for the PLM fit (the reference code uses 500k)")
p.add_argument("--seq-len", type=int, default=1024)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--alpha", type=float, default=0.01, help="L1 strength (reference code default 0.01)")
p.add_argument("--max-iter", type=int, default=1000)
p.add_argument("--n-jobs", type=int, default=80)
args = p.parse_args()

HERE = Path(__file__).resolve().parent
HF_NAME = "google/gemma-2-9b"
SAE_RELEASE = "gemma-scope-9b-pt-res"
SAE_ID = f"layer_{args.layer}/width_16k/average_l0_{args.l0}"

def label(t):
    return f"{t // 1_000_000}M" if t >= 1_000_000 else f"{t // 1000}k"

out_dir = HERE / "data" / "plm"
out_dir.mkdir(parents=True, exist_ok=True)
codes_path = out_dir / f"codes_layer{args.layer}_l0{args.l0}_{label(args.n_tokens)}.npz"

# ── Phase 1: harvest binary SAE codes ───────────────────────────────────────────

if not codes_path.exists():
    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from sae_lens import SAE
    from transformers import AutoModelForCausalLM, AutoTokenizer

    DTYPE = torch.bfloat16
    torch.set_grad_enabled(False)

    tokenizer = AutoTokenizer.from_pretrained(HF_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(HF_NAME, dtype=DTYPE,
                                                 device_map={"": args.device})
    model.eval()
    # Blocks above --layer and the lm_head are irrelevant: drop them and call
    # model.model directly so no logits are computed.
    model.model.layers = torch.nn.ModuleList(model.model.layers[: args.layer + 1])
    torch.cuda.empty_cache()
    base = model.model

    captured = {}
    def hook_fn(module, inputs, output):
        captured["resid"] = (output[0] if isinstance(output, tuple) else output).detach()
    base.layers[args.layer].register_forward_hook(hook_fn)

    print(f"loading SAE {SAE_ID}", flush=True)
    sae = SAE.from_pretrained(SAE_RELEASE, SAE_ID, device=args.device).to(DTYPE)
    sae.eval()
    n_latents = sae.cfg.d_sae
    assert n_latents == 16384

    dataset_sha = HfApi().dataset_info("monology/pile-uncopyrighted").sha
    dataset = load_dataset("monology/pile-uncopyrighted", split="train",
                           streaming=True, revision=dataset_sha)
    print(f"dataset revision {dataset_sha}", flush=True)

    special_ids = torch.tensor(sorted(set(tokenizer.all_special_ids)), device=args.device)
    DOC_BUFFER = 16 * args.batch_size

    all_cols = []    # per batch: firing latent ids, ordered by token (row-major)
    all_counts = []  # per batch: per-valid-token L0, in stream order
    n_valid, n_docs = 0, 0
    t_start = t_log = time.time()
    done = False
    doc_stream = iter(dataset)

    while not done:
        buffer = []
        for doc in doc_stream:
            if doc["text"] and doc["text"].strip():
                buffer.append(doc["text"])
            if len(buffer) >= DOC_BUFFER:
                break
        if not buffer:
            print("corpus exhausted", flush=True)
            break
        buffer.sort(key=len)

        for start in range(0, len(buffer), args.batch_size):
            batch = buffer[start:start + args.batch_size]
            tokens = tokenizer(batch, return_tensors="pt", padding=True,
                               truncation=True, max_length=args.seq_len)
            input_ids = tokens["input_ids"].to(args.device)
            attention_mask = tokens["attention_mask"].to(args.device)
            valid = attention_mask.bool() & ~torch.isin(input_ids, special_ids)  # (B, S)

            base(input_ids=input_ids, attention_mask=attention_mask)
            latents = sae.encode(captured["resid"])              # (B, S, 16k) bf16
            vmask = valid.reshape(-1)
            binary = (latents.reshape(-1, n_latents) > 0) & vmask.unsqueeze(1)
            nz = binary.nonzero()                                # (nnz, 2) row-major
            row_counts = torch.bincount(nz[:, 0], minlength=binary.shape[0])[vmask]
            all_counts.append(row_counts.cpu().numpy().astype(np.int32))
            all_cols.append(nz[:, 1].to(torch.int32).cpu().numpy())
            n_valid += int(vmask.sum().item())
            n_docs += len(batch)

            if time.time() - t_log > 60:
                rate = n_valid / (time.time() - t_start)
                print(f"{n_valid:,}/{args.n_tokens:,} valid tokens, {n_docs:,} docs, "
                      f"{rate:,.0f} tok/s", flush=True)
                t_log = time.time()
            if n_valid >= args.n_tokens:
                done = True
                break

    counts = np.concatenate(all_counts)[:args.n_tokens]
    indptr = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    cols = np.concatenate(all_cols)[:indptr[-1]]
    np.savez(codes_path, indices=cols, indptr=indptr,
             shape=np.array([len(counts), n_latents], dtype=np.int64))
    with open(codes_path.with_suffix(".json"), "w") as f:
        json.dump({
            "model": HF_NAME, "sae_release": SAE_RELEASE, "sae_id": SAE_ID,
            "n_valid_tokens": int(len(counts)), "n_docs_processed": n_docs,
            "n_firings": int(indptr[-1]), "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "dataset": "monology/pile-uncopyrighted", "dataset_split": "train",
            "dataset_revision": dataset_sha,
            "format": "CSR of binary firing patterns (latent > 0), one row per valid "
                      "token in stream order; BOS/special/padding tokens excluded",
        }, f, indent=2)
    print(f"saved {codes_path} ({len(counts):,} tokens, {indptr[-1]:,} firings, "
          f"{(time.time()-t_start)/60:.1f} min)", flush=True)

    del model, base, sae, captured
    torch.cuda.empty_cache()
else:
    print(f"using cached codes {codes_path}", flush=True)

# ── Phase 2: L1 pseudolikelihood fit (goodfire-ai/sae-manifold compute_ising) ───

from scipy import sparse

z = np.load(codes_path)
shape = tuple(int(x) for x in z["shape"])
S_fit = sparse.csr_matrix(
    (np.ones(len(z["indices"]), dtype=np.float32), z["indices"], z["indptr"]),
    shape=shape)
N, F = shape
if args.fit_tokens and args.fit_tokens < N:
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(N, args.fit_tokens, replace=False))
    S_fit = S_fit[idx]
    N = args.fit_tokens
S_fit = S_fit.tocsc()
S_fit.sort_indices()

firing = np.asarray(S_fit.getnnz(axis=0)).ravel()
active = np.where((firing > 0) & (firing < N))[0]
F_active = len(active)
S_fit = S_fit[:, active]
S_fit.sort_indices()
print(f"PLM fit: {N:,} tokens, {F_active}/{F} active latents, "
      f"alpha={args.alpha}, {args.n_jobs} workers", flush=True)

def plm_fit(i):
    # One conditional: latent i's {0,1} indicator regressed on all other latents',
    # L1-penalized — identical settings to the reference implementation.
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    y = np.asarray(S_fit[:, i].todense()).ravel()
    if i == 0:
        X = S_fit[:, 1:]
    elif i == S_fit.shape[1] - 1:
        X = S_fit[:, :-1]
    else:
        X = sparse.hstack([S_fit[:, :i], S_fit[:, i + 1:]], format="csc")
    clf = LogisticRegression(penalty="l1", C=1.0 / args.alpha, solver="liblinear",
                             max_iter=args.max_iter, tol=1e-4, random_state=42)
    clf.fit(X, y)
    hit_max = int(clf.n_iter_[0]) >= args.max_iter
    return i, float(clf.intercept_[0]), clf.coef_[0].astype(np.float32), hit_max

J_active = np.zeros((F_active, F_active), dtype=np.float32)
h_active = np.zeros(F_active, dtype=np.float32)
n_maxiter = 0
t0 = time.time()

ctx = mp.get_context("fork")  # workers inherit S_fit / args copy-on-write
with ctx.Pool(args.n_jobs) as pool:
    for k, (i, intercept, coefs, hit_max) in enumerate(
            pool.imap_unordered(plm_fit, range(F_active), chunksize=4)):
        # {0,1}-parameterization -> ±1 spin convention: J_ij = b_ij/4,
        # h_i = (a_i + Σ_j b_ij/2)/2
        J_active[i, :i] = coefs[:i] / 4
        J_active[i, i + 1:] = coefs[i:] / 4
        h_active[i] = (intercept + coefs.sum() / 2) / 2
        n_maxiter += hit_max
        if (k + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{F_active} fits, {el/60:.1f} min elapsed, "
                  f"ETA {(F_active - k - 1) * el / (k + 1) / 60:.0f} min", flush=True)

J_sym = (J_active + J_active.T) / 2.0
J = np.zeros((F, F), dtype=np.float32)
J[np.ix_(active, active)] = J_sym
h = np.zeros(F, dtype=np.float32)
h[active] = h_active

elapsed = time.time() - t0
nnz = int((np.abs(J_sym) > 1e-6).sum() // 2)
stem = f"J_layer{args.layer}_l0{args.l0}_fit{label(N)}_alpha{args.alpha}"
sparse.save_npz(out_dir / f"{stem}.npz", sparse.csr_matrix(J))
np.save(out_dir / f"{stem}_fields.npy", h)
with open(out_dir / f"{stem}.json", "w") as f:
    json.dump({
        "sae_id": SAE_ID, "fit_tokens": int(N), "harvest_tokens": int(shape[0]),
        "codes_file": codes_path.name, "n_features": F, "n_active": F_active,
        "alpha": args.alpha, "solver": "liblinear",
        "max_iter": args.max_iter, "n_hit_max_iter": n_maxiter,
        "elapsed_min": elapsed / 60, "nnz_couplings": nnz,
        "mean_abs_J": float(np.abs(J_sym[np.triu_indices(F_active, k=1)]).mean()),
        "method": "L1 pseudolikelihood (liblinear), ±1 convention, symmetrized; "
                  "objective replicates compute_ising() in github.com/goodfire-ai/sae-manifold",
    }, f, indent=2)
print(f"PLM done in {elapsed/60:.1f} min: {nnz:,} couplings |J| > 1e-6, "
      f"{n_maxiter} fits hit max_iter; saved {out_dir / (stem + '.npz')}", flush=True)
