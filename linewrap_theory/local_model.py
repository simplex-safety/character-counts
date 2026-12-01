# Loads a line-wrap toy transformer from its standalone checkpoint, with no MLflow dependency: cfg.json (the
# TransformerLens HookedTransformerConfig) and weights.pt (the state dict). Used by local_extract.py and
# harvest_toy_centroids.py.
#
#   from local_model import load_checkpoint
#   model, cfg = load_checkpoint("cfg.json", "weights.pt")
#
# Run on its own, it checks the loader: it builds a random model, saves and reloads its state dict, and
# confirms that the outputs are identical.
#   uv run --project linewrap_theory linewrap_theory/local_model.py
import json
import os
import shutil
import tempfile

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

# hook filter: the residual stream after each block (blocks.n.hook_resid_post) and the RMSNorm output the
# next sublayer reads (blocks.{n+1}.ln1 or ln_final, hook_normalized).
def resid_and_norm_filter(name):
    return name.endswith("hook_resid_post") or name.endswith("ln1.hook_normalized") \
        or name == "ln_final.hook_normalized"


def load_checkpoint(cfg_path, weights_path, device="cpu"):
    """Build a HookedTransformer from a resolved-config JSON and load a
    state_dict (.pt or .safetensors). Returns (model.eval(), cfg_dict)."""
    with open(cfg_path) as f:
        cfg = json.load(f)
    cfg = dict(cfg, device=device)           # override any cuda/mps baked in the export
    if isinstance(cfg.get("dtype"), str):    # cfg.json stores dtype as e.g. "float32"
        cfg["dtype"] = getattr(torch, cfg["dtype"])
    hcfg = HookedTransformerConfig(**cfg)
    model = HookedTransformer(hcfg)
    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(weights_path, device=device)
    else:
        sd = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, cfg


def _self_test():
    cfg = dict(d_model=64, n_heads=8, d_head=8, n_layers=4, n_ctx=512, d_vocab=9,
               act_fn="gelu", gated_mlp=True, normalization_type="RMS",
               positional_embedding_type="rotary", device="cpu")
    m0 = HookedTransformer(HookedTransformerConfig(**cfg)).eval()
    tmp = tempfile.mkdtemp()
    json.dump(cfg, open(f"{tmp}/cfg.json", "w"))
    torch.save(m0.state_dict(), f"{tmp}/weights.pt")

    m1, c1 = load_checkpoint(f"{tmp}/cfg.json", f"{tmp}/weights.pt", device="cpu")
    toks = torch.randint(0, 9, (3, 40))
    with torch.no_grad():
        o0 = m0(toks)
        o1, cache = m1.run_with_cache(toks, names_filter=resid_and_norm_filter)
    assert torch.allclose(o0, o1, atol=1e-6), "round-trip changed the output"
    hooks = sorted(k for k in cache if resid_and_norm_filter(k))
    print(f"round-trip OK — logits identical (max|Δ|={float((o0-o1).abs().max()):.1e})")
    print(f"params: {sum(p.numel() for p in m1.parameters()):,}   d_vocab={c1['d_vocab']}")
    print(f"captured {len(hooks)} hooks, e.g. {hooks[:4]}")
    print(f"resid L1 {tuple(cache['blocks.1.hook_resid_post'].shape)}  "
          f"normed(L2.ln1) {tuple(cache['blocks.2.ln1.hook_normalized'].shape)}")
    # RMSNorm's output (before its gain) has unit RMS, so its norm is √d_model
    n = cache['blocks.2.ln1.hook_normalized']
    rms = (n.pow(2).mean(-1).sqrt())
    print(f"‖normed‖ RMS ≈ {float(rms.mean()):.3f} (unit ⇒ ×√d = {float((n.norm(dim=-1)).mean()):.3f}, √{cfg['d_model']}={cfg['d_model']**0.5:.3f})")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    _self_test()
