"""Belief-free trainer for large nonergodic processes (e.g. linewrap widths 20-150).

Trains a transformer on token data only — NO belief-state computation (no Bayes-optimal
loss, no eval full-history batch, no belief regression / geometry). This avoids the
belief-tensor memory blowup that scales with total states across all components, so the
*exact* process trains fine at any width count (training samples one component per sequence).

It DOES keep an activation-only PCA + CEV monitor (belief-free): every `analysis_every`
steps it caches residual-stream activations on a token-only batch and writes a CEV curve +
a PCA-grid scatter colored by token-derived features (chars-into-line / line-index / position).

Run (from the repository root; the toy of the figures):
    XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project linewrap_theory --extra train \
      linewrap_theory/training/train_simple.py --config-name config_linewrap_w20_150_holdout \
      predictive_model=transformer_d8_h2_ctx512_4L_modern mlflow=local
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.1")

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import jax
import mlflow
import numpy as np
import plotly.graph_objects as go
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from tqdm import tqdm

import simplexity
from simplexity.generative_processes.data_prefetcher import DataPrefetcher
import matrices  # noqa: F401 — registers `linewrap` into HMM_MATRIX_FUNCTIONS

from linewrap_sampler import make_inputs_labels
from linewrap_floors import linewrap_floors
from visualization.pca_grid import plot_pca_grid, write_pca_grid_html
from visualization.styles import PAPER_BG, PLOT_BG, DEFAULT_FONT, TITLE_FONT

CONFIG_DIR = str(Path(__file__).parent / "configs")
CONFIG_NAME = "config.yaml"

# Custom OmegaConf resolvers used by predictive_model configs (e.g. d_head=${div:...}).
OmegaConf.register_new_resolver("mult", lambda x, y: x * y, replace=True)
OmegaConf.register_new_resolver("div", lambda x, y: x // y, replace=True)


def should_run_at_step(step, schedule):
    """True if step falls on an adaptive [start, end, interval] schedule (end None = inf)."""
    if not schedule:
        return False
    for start, end, interval in schedule:
        end = end if end is not None else float("inf")
        if start <= step < end:
            return (step - start) % interval == 0
    return False


@hydra.main(config_path=CONFIG_DIR, config_name=CONFIG_NAME, version_base="1.3")
@simplexity.managed_run(strict=False, verbose=True)
def main(cfg, components: simplexity.Components) -> None:
    assert mlflow.active_run() is not None
    logger = components.get_logger()
    generative_process = components.get_generative_process()
    persister = components.get_persister()
    model = components.get_predictive_model()
    optimizer = components.get_optimizer()
    lr_scheduler = components.get_learning_rate_scheduler()

    model_device = next(model.parameters()).device
    device_arg = model_device if model_device.type == "mps" else None

    n_ctx = int(cfg.predictive_model.instance.cfg.n_ctx)
    bos_token = cfg.generative_process.bos_token
    eos_token = cfg.generative_process.get("eos_token", None)
    sequence_len = n_ctx - int(bos_token is not None) - int(eos_token is not None)
    bos_offset = 1 if bos_token is not None else 0

    # token char-counts for the (belief-free) PCA-grid coloring; newline id = n_char_tokens
    try:
        tc = OmegaConf.select(cfg, "generative_process.instance.components")[0]["process_params"]["token_chars"]
        token_chars = [int(c) for c in tc]
    except Exception:
        token_chars = [1, 2, 3]
    newline_id = len(token_chars)
    # Optional per-CHAR-TOKEN selection pmf (the "which character count comes next" law). Absent
    # => uniform over token_chars, which is the historical process. It is read from the SAME place
    # the process spec puts it, so the data the trainer samples and the exact floors below are
    # driven by one source of truth: the generative_process config.
    tw = OmegaConf.select(cfg, "generative_process.instance.components")[0]["process_params"].get(
        "token_weights", None)
    token_weights = [float(x) for x in tw] if tw is not None else None
    if token_weights is not None:
        z = sum(token_weights)
        token_weights = [x / z for x in token_weights]
        print(f"[process] non-uniform token_weights over {len(token_chars)} char tokens: "
              + " ".join(f"{c}:{w:.5f}" for c, w in zip(token_chars, token_weights)), flush=True)

    batch_size = int(cfg.training.batch_size)
    # Linewrap params for the DIRECT sampler — bypasses NonErgodicGenerativeProcess.generate,
    # which Python-loops over all components and is XLA-compile-pathological at 131 widths.
    comps = OmegaConf.select(cfg, "generative_process.instance.components")
    w_maxes = [int(c["process_params"]["w_max"]) for c in comps]
    weights = OmegaConf.select(cfg, "generative_process.instance.component_weights")
    weights = list(weights) if weights is not None else None

    # Optional held-out widths (cfg.eval_w_maxes): TRAINING excludes these widths; we then ALSO
    # evaluate on them as a separate "eval/loss_heldout" metric. This AUGMENTS (does not replace)
    # the usual in-distribution eval/loss -- that stays a fresh-seed batch over the TRAINED widths,
    # so it remains comparable across runs. The gap (eval/loss_heldout - eval/loss) is the
    # generalization-to-unseen-width signal. When eval_w_maxes is unset, behavior is unchanged.
    held_cfg = OmegaConf.select(cfg, "eval_w_maxes")
    held = sorted({int(w) for w in held_cfg}) if held_cfg else []
    if held:
        held_set = set(held)
        keep = [(w, (weights[i] if weights is not None else 1.0))
                for i, w in enumerate(w_maxes) if w not in held_set]
        train_w_maxes = [w for w, _ in keep]
        train_weights = [wt for _, wt in keep] if weights is not None else None
        missing = [w for w in held if w not in set(w_maxes)]
        print(f"[holdout] training on {len(train_w_maxes)} widths; held-out eval widths = {held}"
              + (f"  !! NOT IN PROCESS: {missing}" if missing else ""), flush=True)
    else:
        train_w_maxes, train_weights = w_maxes, weights

    loss_fn = torch.nn.CrossEntropyLoss()

    def get_loss(outputs, labels):
        return loss_fn(outputs.reshape(-1, outputs.shape[-1]), labels.reshape(-1).long().to(outputs.device))

    def _batch(seed, bs, wm=None, wt=None):
        # wm=None -> the full training distribution (widths AND weights). wm given with wt=None ->
        # uniform over wm (NOT train_weights, whose length wouldn't match a held-out subset).
        rng = np.random.default_rng(seed)
        if wm is None:
            wm, wt = train_w_maxes, train_weights
        inputs, labels, feats = make_inputs_labels(
            rng, bs, sequence_len, wm, token_chars, wt, bos_token, eos_token,
            token_weights=token_weights)
        return (torch.as_tensor(inputs, dtype=torch.long, device=model_device),
                torch.as_tensor(labels, dtype=torch.long, device=model_device), feats)

    def generate(step):
        inp, lab, _ = _batch([int(cfg.seed), int(step)], batch_size)  # train widths
        return inp, lab

    # In-distribution eval: fresh-seed batch over the TRAINED widths (meaning unchanged across runs).
    eval_bs = int(cfg.training.get("analysis_batch_size") or batch_size)
    eval_inputs, eval_labels, eval_feats = _batch([int(cfg.get("eval_seed", 10**9))], eval_bs)
    # Generalization probe: the HELD-OUT widths (only built when some widths are held out).
    ho_inputs = ho_labels = ho_feats = None
    if held:
        ho_inputs, ho_labels, ho_feats = _batch([int(cfg.get("eval_seed", 10**9)), 1], eval_bs, held, None)

    # ---------------------------------------------------------------- exact optimal-loss floors
    # Both floors are properties of the DATA, not of the model, so they are computed once on the
    # FIXED eval batches and logged as constants (see linewrap_floors.py for the derivation):
    #   floor/w      clairvoyant -- the width is known. A valid lower bound on every split.
    #   floor/bayes  the true optimum for the training distribution: prior = the TRAINED widths,
    #                width inferred in-context. eval/gap_bayes = eval/loss - floor/bayes -> 0 iff
    #                the model is Bayes-optimal in distribution.
    # On the held-out split the same Bayes agent still holds the TRAIN prior (the model's own
    # prior), so floor/bayes_trainprior_heldout is a reference, not a bound -- it can sit ABOVE
    # the model. floor/w_heldout is the bound there.
    # The floors respect token_weights, so the empirical-token-law runs are scored against the
    # empirical floor, never a uniform one.
    print("\n[floors] computing exact optimal-loss floors on the fixed eval batches ...", flush=True)
    fl_in = linewrap_floors(eval_labels.detach().cpu().numpy(), eval_feats["char_in_line"],
                            eval_feats["width"], token_chars, train_w_maxes,
                            token_weights=token_weights, prior=train_weights, chunk=32)
    floor_const = {"floor/w": fl_in["floor_w"], "floor/bayes": fl_in["floor_bayes"]}
    print(f"[floors] in-distribution: floor/w {fl_in['floor_w']:.6f}  "
          f"floor/bayes {fl_in['floor_bayes']:.6f} nats", flush=True)
    if held:
        fl_ho = linewrap_floors(ho_labels.detach().cpu().numpy(), ho_feats["char_in_line"],
                                ho_feats["width"], token_chars, held,
                                token_weights=token_weights, chunk=32)
        fl_ho_tp = linewrap_floors(ho_labels.detach().cpu().numpy(), ho_feats["char_in_line"],
                                   ho_feats["width"], token_chars, sorted(set(train_w_maxes) | set(held)),
                                   token_weights=token_weights,
                                   prior=[1.0 if w in set(train_w_maxes) else 0.0
                                          for w in sorted(set(train_w_maxes) | set(held))],
                                   chunk=32, eps=1e-12)
        floor_const["floor/w_heldout"] = fl_ho["floor_w"]
        floor_const["floor/bayes_ownprior_heldout"] = fl_ho["floor_bayes"]
        floor_const["floor/bayes_trainprior_heldout"] = fl_ho_tp["floor_bayes"]
        print(f"[floors] held-out widths {held}: floor/w {fl_ho['floor_w']:.6f}  "
              f"floor/bayes(own prior) {fl_ho['floor_bayes']:.6f}  "
              f"floor/bayes(train prior) {fl_ho_tp['floor_bayes']:.6f} nats", flush=True)
    for k, v in floor_const.items():
        assert np.isfinite(v), f"{k} is not finite ({v}) -- the floor computation is broken"
    logger.log_metrics(0, floor_const)

    def evaluate():
        model.eval()
        with torch.no_grad():
            ev = float(get_loss(model(eval_inputs), eval_labels).item())
            out = {"eval/loss": ev, "eval/gap_bayes": ev - floor_const["floor/bayes"]}
            if held:
                ho = float(get_loss(model(ho_inputs), ho_labels).item())
                out["eval/loss_heldout"] = ho
                out["eval/gap_w_heldout"] = ho - floor_const["floor/w_heldout"]
            return out

    # --- PCA + CEV monitor (activation-only, belief-free) ---
    pca_layers = cfg.get("pca_layers", None)
    if not pca_layers:
        pca_layers = [f"blocks.{i}.hook_resid_post" for i in range(int(cfg.predictive_model.instance.cfg.n_layers))]
    # analysis_every <= 0 turns the whole activation/PCA/CEV/figure pass OFF (no analysis batch,
    # no run_with_cache, no artifacts). Training loss, eval loss, the held-out eval and the floors
    # are unaffected, and so is checkpointing. Used by the c1_15 runs, where the analysis pass was
    # measurably slowing training down and is not what those runs are for.
    analysis_every = int(cfg.get("analysis_every", 2000))
    analysis_on = analysis_every > 0
    if analysis_on:
        analysis_bs = int(cfg.training.get("analysis_batch_size") or 256)
        a_inputs_t, _, a_feats = _batch([int(cfg.get("eval_seed", 10**9)) + 7], analysis_bs)
        a_pos = np.tile(np.arange(sequence_len), (analysis_bs, 1))
        color_arrays = {
            "Chars into line": (a_feats["char_in_line"].reshape(-1).astype(float), "Turbo"),
            "Line index": (a_feats["line_idx"].reshape(-1).astype(float), "Viridis"),
            "Position": (a_pos.reshape(-1).astype(float), "RdBu"),
        }
        viz_dir = TemporaryDirectory()
    else:
        viz_dir = None
        print("[analysis] DISABLED (analysis_every <= 0): no PCA / CEV / activation artifacts",
              flush=True)

    def analysis_step(step):
        if not analysis_on:
            return
        model.eval()
        with torch.no_grad():
            _, cache = model.run_with_cache(a_inputs_t, names_filter=pca_layers)
        cev_fig = go.Figure()
        cev_metrics = {}
        for layer in pca_layers:
            v = cache[layer].detach().cpu().numpy()
            acts = v[:, bos_offset:bos_offset + sequence_len, :].reshape(-1, v.shape[-1])
            pca = PCA(n_components=min(acts.shape[1], 20)).fit(acts)
            cum = np.cumsum(pca.explained_variance_ratio_)
            lname = layer.split(".")[1] if "." in layer else layer
            cev_fig.add_trace(go.Scatter(x=np.arange(1, len(cum) + 1), y=cum, mode="lines+markers", name=f"L{lname}"))
            for k in (1, 2, 3, 5, 10):
                if k <= len(cum):
                    cev_metrics[f"cev/L{lname}/pc{k}"] = float(cum[k - 1])
            cev_metrics[f"cev/L{lname}/n_for_90pct"] = float(np.searchsorted(cum, 0.90) + 1)
            # PCA grid scatter (colored by token-derived features)
            proj = pca.transform(acts)[:, :6]
            if proj.shape[1] >= 6:
                fig = plot_pca_grid(proj, belief_states=None, layer_name=f"{layer} (step {step})",
                                    color_mode_arrays=color_arrays)
                fig.update_layout(margin=dict(l=0, r=20, t=90, b=0))
                if fig.layout.updatemenus:
                    fig.layout.updatemenus[0].update(x=0.0, xanchor="left", y=1.04, yanchor="bottom")
                p = Path(viz_dir.name) / f"pca_grid_{lname}_step{step}.html"
                write_pca_grid_html(fig, str(p))
                logger.log_artifact(str(p), artifact_path=f"activation_plots/pca/L{lname}")
        logger.log_metrics(step, cev_metrics)
        cev_fig.update_layout(title=dict(text=f"CEV by layer — step {step}", font=TITLE_FONT),
                              font=DEFAULT_FONT, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                              xaxis_title="# PCs", yaxis_title="cumulative explained variance",
                              width=800, height=500)
        cp = Path(viz_dir.name) / f"cev_step{step}.html"
        cev_fig.write_html(str(cp), include_plotlyjs="cdn", full_html=True)
        logger.log_artifact(str(cp), artifact_path="activation_plots/cev")
        print(f"[analysis] step {step}: logged CEV + PCA grids for {len(pca_layers)} layers", flush=True)

    accum_steps = int(cfg.training.get("gradient_accumulation_steps", 1) or 1)

    def train_step(step, prefetcher, batch_counter):
        # One optimizer step = `accum_steps` micro-batches, gradients accumulated.
        # Effective batch = batch_size * accum_steps. Each micro-batch uses a unique seed
        # (monotonic batch_counter) so we genuinely see fresh sequences -- not just averaging
        # the same data N times.
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        for _ in range(accum_steps):
            inputs, labels = prefetcher.get(batch_counter[0])
            batch_counter[0] += 1
            loss = get_loss(model(inputs), labels) / accum_steps
            loss.backward()
            total_loss += float(loss.detach().item()) * accum_steps
        optimizer.step()
        mean_loss = total_loss / accum_steps
        if lr_scheduler is not None:
            lr_scheduler.step(mean_loss)
        return mean_loss

    loaded_step = int(cfg.predictive_model.get("load_checkpoint_step") or 0)
    start_step = loaded_step + 1 if loaded_step > 0 else 0
    total_steps = int(cfg.training.num_steps)
    log_cheap = int(cfg.training.log_cheap_every)
    eval_every = int(cfg.training.evaluate_every)

    with DataPrefetcher(generate, lookahead=10) as prefetcher:
        # batch_counter starts at start_step*accum_steps + 1 so resuming lines up; the +1
        # leaves index 0 untouched (the loop's step-0 doesn't fetch a training batch).
        batch_counter = [start_step * accum_steps + 1]
        for step in tqdm(range(start_step, total_steps + 1)):
            if step == 0:
                logger.log_metrics(0, evaluate())
                analysis_step(0)
                continue
            loss = train_step(step, prefetcher, batch_counter)
            if step % log_cheap == 0:
                logger.log_metrics(step, {"train/loss": loss,
                                          "train/learning_rate": optimizer.param_groups[0]["lr"]})
                print(f"[train] step {step} train/loss {loss:.4f}", flush=True)
            if step % eval_every == 0:
                ev = evaluate()
                logger.log_metrics(step, ev)
                gap = f" | heldout {ev['eval/loss_heldout']:.4f}" if "eval/loss_heldout" in ev else ""
                print(f"[eval]  step {step} eval/loss {ev['eval/loss']:.4f}{gap}", flush=True)
            if analysis_on and step % analysis_every == 0:
                analysis_step(step)
            if cfg.training.checkpoint_schedule:
                should_save = should_run_at_step(step, cfg.training.checkpoint_schedule)
            else:
                should_save = step % cfg.training.checkpoint_every == 0
            if should_save:
                persister.save_weights(model, step)

    sample_inputs = generate(0)[0]
    persister.save_model_to_registry(model, cfg.predictive_model.name or "linewrap_model",
                                     model_inputs=sample_inputs, step=total_steps + 1)
    if viz_dir is not None:
        viz_dir.cleanup()


if __name__ == "__main__":
    main()
