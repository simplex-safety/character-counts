"""Compute CEV (cumulative explained variance) for position x convergence subgroups."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import jax.numpy as jnp
import numpy as np
import torch

from simplexity.analysis.pca import compute_weighted_pca

from visualization._types import GroupKey, GroupedCEVHistory

MIN_SAMPLES_FOR_PCA = 2


def make_position_groups(seq_len: int) -> dict[str, tuple[int, int]]:
    """Build position groups relative to sequence length.

    Returns {name: (lo, hi)} where lo is inclusive, hi is exclusive.
    """
    q1 = seq_len // 4
    q3 = 3 * seq_len // 4
    return {
        "all": (0, seq_len),
        "early": (0, q1),
        "mid": (q1, q3),
        "late": (q3, seq_len),
    }


def make_convergence_masks(
    p_component: np.ndarray,
    num_components: int,
    threshold: float = 0.7,
) -> dict[str, np.ndarray]:
    """Create boolean convergence masks from component probability arrays.

    Args:
        p_component: [n_samples, num_components] — P(Ci) for each sample.
        num_components: number of generative process components.
        threshold: probability threshold for convergence.

    Returns:
        {name: bool_mask} for all, converged, non-converged, converged(C1), ...
    """
    n = p_component.shape[0]
    masks: dict[str, np.ndarray] = {"all": np.ones(n, dtype=bool)}

    converged_any = np.zeros(n, dtype=bool)
    for i in range(num_components):
        mask = p_component[:, i] >= threshold
        masks[f"converged(C{i + 1})"] = mask
        converged_any |= mask

    masks["converged"] = converged_any
    masks["non-converged"] = ~converged_any
    return masks


def extract_component_probs_6d(
    beliefs_6d: np.ndarray,
    num_components: int = 2,
    states_per_component: int = 3,
) -> np.ndarray:
    """Extract P(Ci) from 6D belief states (2 components x 3 states).

    Args:
        beliefs_6d: [..., 6] belief array.
        num_components: number of mixture components.
        states_per_component: HMM states per component.

    Returns:
        [..., num_components] array of component probabilities.
    """
    probs = []
    for i in range(num_components):
        start = i * states_per_component
        end = start + states_per_component
        probs.append(beliefs_6d[..., start:end].sum(axis=-1))
    return np.stack(probs, axis=-1)


def compute_grouped_cev(
    activations: dict[str, np.ndarray],
    p_component: np.ndarray,
    *,
    seq_len: int,
    has_bos: bool,
    num_components: int,
    convergence_threshold: float = 0.7,
    max_components: int | None = 15,
) -> dict[str, dict[GroupKey, np.ndarray]]:
    """Compute CEV for each (position, convergence) group for each layer.

    Args:
        activations: {layer_name: [batch, ctx_len, d_model]} numpy arrays.
        p_component: [batch, belief_len, num_components] component probabilities.
        seq_len: number of real token positions (excluding BOS).
        has_bos: whether position 0 in activations is a BOS token.
        num_components: number of generative process components.
        convergence_threshold: P(Ci) threshold for convergence.
        max_components: max PCA components to include in CEV.

    Returns:
        {layer_name: {(pos_group, conv_group): cumvar_array}}
    """
    pos_groups = make_position_groups(seq_len)
    results: dict[str, dict[GroupKey, np.ndarray]] = {}

    for layer_name, acts in activations.items():
        # acts: [batch, ctx_len, d_model]
        if acts.ndim != 3:
            continue

        batch, ctx_len, d_model = acts.shape

        # Align activations with beliefs, skipping BOS
        if has_bos:
            acts_aligned = acts[:, 1:, :]  # [batch, seq_len, d_model]
            p_comp_aligned = p_component[:, 1:, :]  # [batch, seq_len, num_comp]
        else:
            # Without BOS, beliefs may have seq_len = ctx_len - 1 (initial belief dropped)
            belief_len = p_component.shape[1]
            if belief_len < ctx_len:
                acts_aligned = acts[:, -belief_len:, :]
            else:
                acts_aligned = acts
            p_comp_aligned = p_component

        effective_batch, effective_seq, _ = acts_aligned.shape

        # Flatten to [batch * seq_len, ...]
        acts_flat = acts_aligned.reshape(-1, d_model)
        p_comp_flat = p_comp_aligned.reshape(-1, num_components)
        positions = np.tile(np.arange(effective_seq), effective_batch)

        conv_masks = make_convergence_masks(p_comp_flat, num_components, convergence_threshold)

        layer_results: dict[GroupKey, np.ndarray] = {}
        for pos_name, (lo, hi) in pos_groups.items():
            pos_mask = (positions >= lo) & (positions < hi)
            for conv_name, conv_mask in conv_masks.items():
                combined = pos_mask & conv_mask
                n_selected = int(combined.sum())
                if n_selected < MIN_SAMPLES_FOR_PCA:
                    continue

                subset = acts_flat[combined]
                try:
                    pca_result = compute_weighted_pca(jnp.asarray(subset))
                    cumvar = np.asarray(
                        jnp.cumsum(pca_result["explained_variance_ratio"])
                    )
                    if max_components is not None:
                        cumvar = cumvar[: int(max_components)]
                    if np.all(np.isfinite(cumvar)):
                        layer_results[(pos_name, conv_name)] = cumvar
                except Exception as e:
                    logging.debug(
                        f"Grouped CEV PCA failed for {layer_name} "
                        f"({pos_name}/{conv_name}, n={n_selected}): {e}"
                    )

        if layer_results:
            results[layer_name] = layer_results

    return results


def update_grouped_cev_history(
    history: GroupedCEVHistory,
    grouped_results: dict[str, dict[GroupKey, np.ndarray]],
    *,
    step: int,
) -> None:
    """Append grouped CEV results for one training step."""
    for layer_name, groups in grouped_results.items():
        if layer_name not in history:
            history[layer_name] = {}
        for group_key, cumvar in groups.items():
            if group_key not in history[layer_name]:
                history[layer_name][group_key] = []
            history[layer_name][group_key].append(
                {"step": int(step), "cumvar": cumvar}
            )


__all__ = [
    "compute_grouped_cev",
    "extract_component_probs_6d",
    "make_convergence_masks",
    "make_position_groups",
    "update_grouped_cev_history",
]
