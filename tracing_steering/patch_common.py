# Shared machinery for the all-layer cross-language patching + steering experiments.
#
# Geometry (per condition c, layer L, from cached per-k means mu_c(k)):
#   centroid  alpha_c = mean_k mu_c(k)
#   subspace  U_c     = top-r right singular vectors of [mu_c(k) - alpha_c]_k   ([d, r])
# This is the *conditioned-means* (condition-centered) PCA — each condition's own per-k
# means centered by its own mean over k. NOT language-centered joint PCA.
#
# Readout per content position t (residual stream h after decoder layer L):
#   P(break)      = sum of softmax prob over all vocab tokens whose text starts with "\n"
#   top-1 break   = argmax token is a break token
#   true break    = the actual next token is a break token
#   true count k  = chars-since-last-newline at t (exact, offset mappings)

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

CACHE_ALL36 = "cache/qwen3-8b-base/multilingual-simple-all36"
DATA_DIR = "data"
MODEL_ID = "Qwen/Qwen3-8B-Base"
MODEL_LABEL = "Qwen3-8B-Base"
ALL_CONDITIONS = ["english", "translated_fr", "native_fr", "translated_ru", "native_ru",
                  "translated_ar", "native_ar", "translated_zh", "native_zh"]
LINE_WIDTHS = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
K_LO, K_HI = 20, 150       # char-count window for subspace fit
RANK = 5                   # count-subspace rank (matches cka_angles / cross_patch)


# ─────────────────────────── geometry ───────────────────────────

def load_means(cache_root, cond, layer):
    import torch
    p = Path(cache_root) / cond / f"layer{layer}_results.pt"
    if not p.exists():
        return None
    d = torch.load(p, weights_only=False)
    return {int(k): v.float() for k, v in zip(d["k_values"], d["mean_acts"])}


def geometry(cache_root, conditions, layer, rank=RANK, k_lo=K_LO, k_hi=K_HI):
    """Per-condition {alpha [d], U [d,r], means {k: vec}, ks} at one layer; shared k window."""
    import torch
    means = {c: load_means(cache_root, c, layer) for c in conditions}
    means = {c: m for c, m in means.items() if m}
    ks = sorted(set.intersection(*[set(m) for m in means.values()]))
    ks = [k for k in ks if k_lo <= k <= k_hi]
    geo = {}
    for c, m in means.items():
        M = torch.stack([m[k] for k in ks])
        alpha = M.mean(0)
        _, _, Vh = torch.linalg.svd(M - alpha, full_matrices=False)
        geo[c] = {"alpha": alpha, "U": Vh[:rank].T.contiguous(), "means": m, "ks": ks}
    return geo, ks


def patch_vectors(geo, donor, recip, kprime):
    """{k': (w_raw, w_aligned)} plus (alpha_R, U_R). raw = P_R v_donor(k') (Σ-attenuated);
    aligned rotates donor coords into the recipient basis via the principal-vector rotation."""
    import torch
    Ud, Ur = geo[donor]["U"], geo[recip]["U"]
    ad = geo[donor]["alpha"]
    A, S, Bt = torch.linalg.svd(Ud.T @ Ur)
    Rstar = Bt.T @ A.T
    out = {}
    for k in kprime:
        if k not in geo[donor]["means"]:
            continue
        v = geo[donor]["means"][k] - ad
        out[k] = (Ur @ (Ur.T @ v), Ur @ (Rstar @ (Ud.T @ v)))
    return out


def self_patch_table(geo, recip, max_k):
    """W[k] = P_R (mu_R(k) - alpha_R) for every cached k of the recipient — the null patch
    (inject a position's OWN true count). Returns ([max_k+1, d] tensor, available mask)."""
    import torch
    U, a, m = geo[recip]["U"], geo[recip]["alpha"], geo[recip]["means"]
    d = a.shape[0]
    W = torch.zeros((max_k + 1, d))
    avail = torch.zeros(max_k + 1, dtype=torch.bool)
    for k, mu in m.items():
        if 0 <= k <= max_k:
            W[k] = U @ (U.T @ (mu - a))
            avail[k] = True
    return W, avail


def random_subspace(d, rank, layer, seed=1234):
    """Fixed random orthonormal subspace + fixed unit injection coords within it, per layer.
    The magnitude-matched control: swap a random subspace and inject w = U_rand g · ||w_aligned||,
    so any effect of sheer perturbation size shows up here, count-specific effects don't."""
    import torch
    g = torch.Generator().manual_seed(seed + 7919 * layer)
    Q, _ = torch.linalg.qr(torch.randn(d, rank, generator=g))
    coords = torch.randn(rank, generator=g)
    return Q[:, :rank].contiguous(), coords / coords.norm()


def geom_diagnostics(geo, donor, recip, ks, pv):
    """Principal-angle cosines, linear CKA, and energy-weighted retained magnitude."""
    import torch
    sv = torch.linalg.svdvals(geo[donor]["U"].T @ geo[recip]["U"]).clamp(0, 1)
    Xd = torch.stack([geo[donor]["means"][k] for k in ks]); Xd = Xd - Xd.mean(0)
    Xr = torch.stack([geo[recip]["means"][k] for k in ks]); Xr = Xr - Xr.mean(0)
    Ka, Kb = Xd @ Xd.T, Xr @ Xr.T
    cka = float((Ka * Kb).sum() / (Ka.norm() * Kb.norm() + 1e-12))
    mr = [float(w_raw.norm() / (w_al.norm() + 1e-9)) for w_raw, w_al in pv.values()]
    return {"cos1": float(sv.max()), "meancos": float(sv.mean()), "cka": cka,
            "mag_ratio": float(np.mean(mr)) if mr else float("nan")}


# ─────────────────────────── model + eval data ───────────────────────────

def break_token_ids(tokenizer):
    return [i for i in range(tokenizer.vocab_size) if tokenizer.decode([i]).startswith("\n")]


def load_model(gpu):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    torch.set_num_threads(8)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}).eval()
    return model, tok


def tokenize_eval(tokenizer, repo, cond, n_seq, seed=42, max_tokens=1024, bs=16):
    """Batches of (ids, attn, labels, widths) for one condition. labels = true char count
    or -1; widths = the wrap line-width of each row's sequence."""
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    from common import CONDITION_META, char_counts_from_offsets, read_examples, wrap_text
    proses = read_examples(Path(repo) / DATA_DIR / f"{cond}.txt")
    max_k = max(LINE_WIDTHS)
    seqs = []
    for w in LINE_WIDTHS:
        for p in proses:
            s = wrap_text(p, w, CONDITION_META[cond]["wrap"])
            if s.strip() and "\n" in s:
                seqs.append((s, w))
    random.Random(seed).shuffle(seqs)
    seqs = seqs[:n_seq]
    pad = tokenizer.pad_token_id
    batches = []
    for st in range(0, len(seqs), bs):
        chunk = seqs[st:st + bs]
        ids_l, lab_l = [], []
        for text, _ in chunk:
            enc = tokenizer(text, return_offsets_mapping=True, truncation=True,
                            max_length=max_tokens)
            ids_l.append(enc["input_ids"])
            lab_l.append(char_counts_from_offsets(text, enc["offset_mapping"], max_k))
        ml = max(len(x) for x in ids_l)
        ids = torch.full((len(ids_l), ml), pad, dtype=torch.long)
        attn = torch.zeros((len(ids_l), ml), dtype=torch.long)
        lab = torch.full((len(ids_l), ml), -1, dtype=torch.long)
        for i, (x, y) in enumerate(zip(ids_l, lab_l)):
            ids[i, :len(x)] = torch.tensor(x)
            attn[i, :len(x)] = 1
            lab[i, :len(y)] = torch.tensor(y)
        widths = torch.tensor([w for _, w in chunk], dtype=torch.long)
        batches.append((ids, attn, lab, widths))
    return batches


class Patcher:
    """Forward hook on a decoder layer: at masked positions replace the count-subspace
    component (subtract P(h - alpha), add w). w may be [d] (global injection) or [B,T,d]
    (per-position, e.g. self-patch). With U=None, only adds w (steering mode)."""

    def __init__(self):
        self.on = False
        self.U = self.alpha = self.w = self.mask = None

    def hook(self, module, inp, out):
        if not self.on:
            return out
        import torch
        h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        if self.U is not None:
            count = ((hf - self.alpha) @ self.U) @ self.U.T
            h_new = hf - count + self.w
        else:
            h_new = hf + self.w
        hf = torch.where(self.mask.unsqueeze(-1), h_new, hf)
        h2 = hf.to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


# ─────────────────────────── readout ───────────────────────────

def make_break_lookup(vocab_size, break_ids, device):
    import torch
    lk = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    lk[torch.tensor(break_ids, device=device)] = True
    return lk


def position_readout(logits, ids, vmask, break_ids, break_lookup, chunk=2048):
    """Per valid position: P_break, argmax-is-break, true-next-is-break. logits [B,T,V].
    float32 softmax is done in position chunks to bound peak memory ([N,V] fp32 copies
    OOM when sharing a GPU)."""
    import torch
    lg_all = logits[vmask]                            # [N, V] bf16
    pbs, t1s = [], []
    for st in range(0, lg_all.shape[0], chunk):
        lg = lg_all[st:st + chunk].float()
        probs = lg.softmax(-1)
        pbs.append(probs[:, break_ids].sum(1))
        t1s.append(break_lookup[lg.argmax(-1)])
    nxt = torch.roll(ids, shifts=-1, dims=1)          # next token id at each position
    true_break = break_lookup[nxt[vmask]]
    if not pbs:                                       # no valid positions in this batch
        # (e.g. every seq has <= skip_lines newlines, common for char-wrapped zh at wide W);
        # return empties so the caller's np.concatenate skips this batch cleanly.
        return (lg_all.new_zeros(0, dtype=torch.float32),
                true_break.new_zeros(0), true_break)
    return torch.cat(pbs), torch.cat(t1s), true_break


def valid_mask(lab, device):
    """Positions with a true count label, excluding the final position of each row."""
    v = lab.clone()
    v[:, -1] = -1
    return (v >= 0).to(device)


def run_clean(model, batches, break_ids, break_lookup, device):
    """Clean per-position stats: true k, P_break, top1-is-break, true-is-break."""
    import torch
    K, P, T1, TB = [], [], [], []
    for ids, attn, lab, _w in batches:
        ids_d, attn_d = ids.to(device), attn.to(device)
        vm = valid_mask(lab, device)
        with torch.no_grad():
            out = model(input_ids=ids_d, attention_mask=attn_d)
        pb, t1, tb = position_readout(out.logits, ids_d, vm, break_ids, break_lookup)
        K.append(lab[vm.cpu()])
        P.append(pb.cpu()); T1.append(t1.cpu()); TB.append(tb.cpu())
    return (torch.cat(K).numpy(), torch.cat(P).numpy(),
            torch.cat(T1).numpy(), torch.cat(TB).numpy())


def run_patched(model, patcher, batches, break_ids, break_lookup, device,
                alpha=None, U=None, w=None, w_table=None, w_avail=None):
    """One patched pass. Either global w [d], or per-position via w_table [max_k+1, d]
    (+ w_avail mask) indexed by each position's true k. Returns per-position
    (p_break, top1_break) over valid positions, in clean-run order."""
    import torch
    P, T1 = [], []
    patcher.alpha = alpha.to(device) if alpha is not None else None
    patcher.U = U.to(device) if U is not None else None
    wt = w_table.to(device) if w_table is not None else None
    wa = w_avail.to(device) if w_avail is not None else None
    for ids, attn, lab, _w in batches:
        ids_d, attn_d = ids.to(device), attn.to(device)
        vm = valid_mask(lab, device)
        if wt is not None:
            labc = lab.to(device).clamp(min=0)
            patcher.w = wt[labc]                      # [B,T,d]
            patcher.mask = vm & wa[labc]
        else:
            patcher.w = w.to(device)
            patcher.mask = vm
        patcher.on = True
        with torch.no_grad():
            out = model(input_ids=ids_d, attention_mask=attn_d)
        patcher.on = False
        pb, t1, _ = position_readout(out.logits, ids_d, vm, break_ids, break_lookup)
        P.append(pb.cpu()); T1.append(t1.cpu())
    return torch.cat(P).numpy(), torch.cat(T1).numpy()


# ─────────────────────────── metrics ───────────────────────────

def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def patch_metrics(p_patch, t1_patch, clean):
    """Summary metrics for one (k', variant) pass vs the clean run.
    clean = (k_true, p_clean, t1_clean, true_break)."""
    k_true, p_clean, t1_clean, true_break = clean
    cont = ~true_break                       # ground truth: next token is content
    brk = true_break
    m = {
        "mean_pbreak": float(p_patch.mean()),
        "mean_dlogodds": float((logit(p_patch) - logit(p_clean)).mean()),
        "mean_dp": float((p_patch - p_clean).mean()),
        # break-decision accuracy vs TRUE labels (the task accuracy under patching)
        "acc": float((t1_patch == true_break).mean()),
        # induction: mid-line content positions where clean said continue -> patch says break
        "induct_rate": float(t1_patch[cont & ~t1_clean].mean()) if (cont & ~t1_clean).any() else float("nan"),
        # suppression: pre-break positions where clean said break -> patch says continue
        "suppress_rate": float((~t1_patch[brk & t1_clean]).mean()) if (brk & t1_clean).any() else float("nan"),
    }
    return m


def drive_and_rho(by_kprime, key="mean_pbreak"):
    """break-drive (top minus bottom k' tercile) + Spearman rho over the k' sweep.
    Keys may be ints (live) or strings (JSON round-trip) — always sort numerically."""
    from scipy.stats import spearmanr
    ks = sorted(by_kprime, key=lambda k: int(k))
    vals = [by_kprime[k][key] for k in ks]
    n = len(ks)
    t = max(1, n // 3)
    drive = float(np.mean(vals[-t:]) - np.mean(vals[:t]))
    rho = float(spearmanr(ks, vals).statistic) if n >= 3 else float("nan")
    return drive, rho


def clean_summary(clean):
    k_true, p_clean, t1_clean, true_break = clean
    return {
        "acc": float((t1_clean == true_break).mean()),
        "mean_pbreak": float(p_clean.mean()),
        "frac_break_positions": float(true_break.mean()),
        "n_positions": int(len(k_true)),
        "break_recall": float(t1_clean[true_break].mean()) if true_break.any() else float("nan"),
        "false_break_rate": float(t1_clean[~true_break].mean()),
    }
