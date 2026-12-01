"""Belief simplex visualizations - grid of 3D scatter plots for ground truth vs predicted.

Shows belief distributions for each factor (dim >= 3) on the probability simplex:
- Rows: Ground truth (top) vs Predicted (bottom)
- Columns: One per factor with dim >= 3
- For dim=3: raw 3D scatter on the simplex
- For dim>3: PCA to 3D before plotting
- Coloring: RGB mapped to 3 coordinates (raw or PCA-projected)
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from omegaconf import DictConfig

from visualization.slider import DISPLAY_CONTROLS_CSS, inject_slider_into_html
from visualization.styles import TITLE_FONT, PAPER_BG, PLOT_BG, DEFAULT_FONT

# Vertex colors for 3-state simplex (state 0=red, state 1=green, state 2=blue)
SIMPLEX_VERTEX_COLORS = np.array([
    [255, 50, 50],   # State 0: red
    [50, 200, 50],   # State 1: green
    [50, 50, 255],   # State 2: blue
], dtype=float)


_DISPLAY_CONTROLS_JS = """
<script>
(function() {
    var plotEl = document.querySelector('.plotly-graph-div');
    if (!plotEl) return;

    var defaultSize = DEFAULT_SIZE;
    var defaultOpacity = DEFAULT_OPACITY;

    var container = document.createElement('div');
    container.className = 'display-controls-container';
    container.innerHTML =
        '<div class="display-controls-title">Display Controls</div>' +
        '<div class="display-control-row">' +
        '  <span class="display-control-label">Marker Size</span>' +
        '  <input type="range" class="display-control-slider" id="sizeSlider" min="1" max="20" value="' + defaultSize + '" step="0.5">' +
        '  <span class="display-control-value" id="sizeValue">' + defaultSize + '</span>' +
        '</div>' +
        '<div class="display-control-row">' +
        '  <span class="display-control-label">Opacity</span>' +
        '  <input type="range" class="display-control-slider" id="opacitySlider" min="0.1" max="1" value="' + defaultOpacity + '" step="0.05">' +
        '  <span class="display-control-value" id="opacityValue">' + defaultOpacity.toFixed(2) + '</span>' +
        '</div>';

    plotEl.parentNode.insertBefore(container, plotEl.nextSibling);

    var sizeSlider = document.getElementById('sizeSlider');
    var opacitySlider = document.getElementById('opacitySlider');
    var sizeValue = document.getElementById('sizeValue');
    var opacityValue = document.getElementById('opacityValue');

    function updateMarkers() {
        var size = parseFloat(sizeSlider.value);
        var opacity = parseFloat(opacitySlider.value);
        sizeValue.textContent = size;
        opacityValue.textContent = opacity.toFixed(2);
        Plotly.restyle(plotEl, {'marker.size': size, 'marker.opacity': opacity});
    }

    sizeSlider.addEventListener('input', updateMarkers);
    opacitySlider.addEventListener('input', updateMarkers);
})();
</script>
"""


def _compute_simplex_colors(beliefs_3d: np.ndarray) -> list[str]:
    """Compute colors as weighted mix of vertex colors for 3-state beliefs.

    Normalizes beliefs to sum=1 before computing colors so that the color
    reflects the belief direction regardless of magnitude (mixing weight).

    Args:
        beliefs_3d: Array of shape [n_samples, 3] with belief values
            (may be unnormalized/weighted).

    Returns:
        List of RGB color strings.
    """
    row_sums = beliefs_3d.sum(axis=-1, keepdims=True)
    normalized = np.where(
        np.abs(row_sums) > 1e-10,
        beliefs_3d / row_sums,
        1.0 / 3,
    )
    # Clip negative values (GHMM normalizing eigenvectors) before color mapping
    rgb = np.clip(normalized, 0, 1) @ SIMPLEX_VERTEX_COLORS
    rgb = np.clip(rgb, 0, 255).astype(int)
    return [f"rgb({r}, {g}, {b})" for r, g, b in rgb]


def _coerce_config(config: Any) -> dict[str, Any]:
    """Coerce config to dict with defaults."""
    from visualization.configs import BeliefSimplexVizConfig

    if config is None:
        cfg = BeliefSimplexVizConfig()
    elif isinstance(config, BeliefSimplexVizConfig):
        cfg = config
    elif isinstance(config, DictConfig):
        from omegaconf import OmegaConf
        cfg = BeliefSimplexVizConfig.from_dict(OmegaConf.to_container(config, resolve=True))
    elif isinstance(config, Mapping):
        cfg = BeliefSimplexVizConfig.from_dict(config)
    else:
        cfg = BeliefSimplexVizConfig()

    return {f.name: getattr(cfg, f.name) for f in fields(cfg)}


def plot_belief_simplex_grid(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    step: int,
    layer_name: str,
    factor_dims: list[int],
    factor_names: list[str] | None = None,
    component_groups: list[tuple[str, list[int]]] | None = None,
    overall_rmse: float | None = None,
    factor_rmse_scores: list[float] | None = None,
    config: Any = None,
    title: str | None = None,
) -> go.Figure:
    """Plot grid of belief simplex scatter plots for each factor with dim >= 3.

    For dim=3 factors, plots raw 3D scatter on the simplex.
    For dim>3 factors, uses PCA to project to 3D before plotting.

    Args:
        y_true: Ground truth belief states, shape [n_samples, total_dim]
        y_pred: Predicted belief states, shape [n_samples, total_dim]
        step: Training step number
        layer_name: Name of the layer being visualized
        factor_dims: Dimension of each factor (e.g., [2, 3, 4, 3])
        factor_names: Names for each factor (if None, uses "Factor i")
        component_groups: Component grouping for visual brackets (see belief_regression.py).
        config: Visualization configuration
        title: Optional custom title

    Returns:
        Plotly Figure with 2 x N grid (N = number of factors with dim >= 3)
    """
    cfg = _coerce_config(config)

    if factor_names is None:
        factor_names = [f"Factor {i}" for i in range(len(factor_dims))]

    # Find factors with dim >= 3 and their offsets in the concatenated array
    # Also build col_remap: original factor index → simplex column index
    simplex_factors = []  # list of (name, offset, dim)
    col_remap: dict[int, int] = {}
    offset = 0
    for i, dim in enumerate(factor_dims):
        if dim >= 3:
            col_remap[i] = len(simplex_factors)
            simplex_factors.append((factor_names[i], offset, dim))
        offset += dim

    if not simplex_factors:
        raise ValueError(f"No factors with dim >= 3 found in factor_dims={factor_dims}")

    n_cols = len(simplex_factors)
    n_samples = y_true.shape[0]

    # Subsample if needed
    max_samples = cfg["max_samples"]
    if n_samples > max_samples:
        indices = np.random.choice(n_samples, max_samples, replace=False)
        y_true = y_true[indices]
        y_pred = y_pred[indices]
        n_samples = max_samples

    if title is None:
        title = f"Belief Simplex - {layer_name} - Step {step}"
    if overall_rmse is not None and factor_rmse_scores is not None:
        per_factor_text = ", ".join(
            f"F{i}: {rmse:.3f}" for i, rmse in enumerate(factor_rmse_scores)
        )
        title += f"<br><sup>Overall RMSE: {overall_rmse:.4f} | {per_factor_text}</sup>"

    # Build subplot specs and titles
    specs = [[{"type": "scene"} for _ in range(n_cols)] for _ in range(2)]
    subplot_titles = []
    for name, _, _ in simplex_factors:
        subplot_titles.append(f"Ground Truth ({name})")
    for name, _, _ in simplex_factors:
        subplot_titles.append(f"Predicted ({name})")

    fig = make_subplots(
        rows=2,
        cols=n_cols,
        specs=specs,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.05,
        vertical_spacing=0.08,
    )

    marker_size = cfg["marker_size"]
    marker_opacity = cfg["marker_opacity"]

    for col_idx, (name, start, dim) in enumerate(simplex_factors):
        # Extract beliefs for this factor and reduce to 3D if needed
        true_full = y_true[:, start:start + dim]
        pred_full = y_pred[:, start:start + dim]

        if dim == 3:
            true_3d = true_full
            pred_3d = pred_full
        else:
            # PCA to 3D for dim > 3
            from sklearn.decomposition import PCA
            pca = PCA(n_components=3)
            combined = np.concatenate([true_full, pred_full], axis=0)
            pca.fit(combined)
            true_3d = pca.transform(true_full)
            pred_3d = pca.transform(pred_full)

        # Per-factor coloring from ground truth
        colors = _compute_simplex_colors(true_3d)

        # Row 1: Ground truth
        fig.add_trace(
            go.Scatter3d(
                x=true_3d[:, 0], y=true_3d[:, 1], z=true_3d[:, 2],
                mode="markers",
                marker=dict(size=marker_size, color=colors, opacity=marker_opacity),
                showlegend=False,
                hovertemplate="S0: %{x:.3f}<br>S1: %{y:.3f}<br>S2: %{z:.3f}<extra></extra>",
            ),
            row=1, col=col_idx + 1,
        )

        # Row 2: Predicted
        fig.add_trace(
            go.Scatter3d(
                x=pred_3d[:, 0], y=pred_3d[:, 1], z=pred_3d[:, 2],
                mode="markers",
                marker=dict(size=marker_size, color=colors, opacity=marker_opacity),
                showlegend=False,
                hovertemplate="S0: %{x:.3f}<br>S1: %{y:.3f}<br>S2: %{z:.3f}<extra></extra>",
            ),
            row=2, col=col_idx + 1,
        )

        # Compute consistent ranges across GT and predicted for this factor
        all_vals = np.concatenate([true_3d, pred_3d])
        val_range = [
            float(all_vals.min()) - 0.05,
            float(all_vals.max()) + 0.05,
        ]

        axis_cfg = dict(range=val_range)
        axis_labels = ("S0", "S1", "S2") if dim == 3 else ("PC1", "PC2", "PC3")
        scene_kwargs = dict(
            xaxis=dict(title=axis_labels[0], **axis_cfg),
            yaxis=dict(title=axis_labels[1], **axis_cfg),
            zaxis=dict(title=axis_labels[2], **axis_cfg),
            aspectmode="cube",
        )

        # Scene indices: row-major — row r, col c → scene (r * n_cols + c + 1)
        for row_offset in range(2):
            scene_num = row_offset * n_cols + col_idx + 1
            scene_name = "scene" if scene_num == 1 else f"scene{scene_num}"
            fig.update_layout(**{scene_name: scene_kwargs})

    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT),
        height=cfg["height"],
        width=max(cfg["width"], 500 * n_cols),
        showlegend=False,
        margin=dict(l=20, r=20, t=100, b=20),
        font=DEFAULT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
    )

    # Add component group brackets above subplot titles
    if component_groups is not None:
        from visualization.belief_regression import _add_component_group_annotations
        _add_component_group_annotations(fig, component_groups, n_cols, col_remap=col_remap)
        fig.update_layout(margin=dict(l=20, r=20, t=140, b=20))

    fig._display_controls_meta = {
        "marker_size": marker_size,
        "marker_opacity": marker_opacity,
    }

    return fig


def write_belief_simplex_html(fig: go.Figure, path: str, include_plotlyjs: str = "cdn") -> None:
    """Write belief simplex figure to HTML with display controls."""
    html_content = fig.to_html(include_plotlyjs=include_plotlyjs, full_html=True)

    meta = getattr(fig, "_display_controls_meta", None)
    if meta:
        js = _DISPLAY_CONTROLS_JS
        js = js.replace("DEFAULT_SIZE", str(meta["marker_size"]))
        js = js.replace("DEFAULT_OPACITY", str(meta["marker_opacity"]))
        html_content = inject_slider_into_html(html_content, DISPLAY_CONTROLS_CSS, js)

    with open(path, "w") as f:
        f.write(html_content)


__all__ = ["plot_belief_simplex_grid", "write_belief_simplex_html", "SIMPLEX_VERTEX_COLORS"]
