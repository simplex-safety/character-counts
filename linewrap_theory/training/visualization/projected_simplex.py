"""Projected belief simplex visualization - grid of 2D scatter plots.

Projects each 3-state factor's beliefs onto the 2D simplex plane
perpendicular to (1,1,1) using an orthonormal basis.

- Rows: Ground truth (top) vs Predicted (bottom)
- Columns: One per 3-state factor
- Coloring: Per-factor RGB mapped to 3 simplex vertices
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from omegaconf import DictConfig

from visualization.belief_simplex import _compute_simplex_colors
from visualization.slider import DISPLAY_CONTROLS_CSS, inject_slider_into_html
from visualization.styles import TITLE_FONT, PAPER_BG, PLOT_BG, DEFAULT_FONT

# Orthonormal basis for 2D simplex projection (perpendicular to (1,1,1))
_E1 = np.array([1, -1, 0]) / np.sqrt(2)
_E2 = np.array([1, 1, -2]) / np.sqrt(6)


def _project_simplex_2d(points_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D simplex coordinates to 2D by removing the (1,1,1) component."""
    return points_3d @ _E1, points_3d @ _E2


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


def _coerce_config(config: Any) -> dict[str, Any]:
    """Coerce config to dict with defaults."""
    from visualization.configs import ProjectedSimplexVizConfig

    if config is None:
        cfg = ProjectedSimplexVizConfig()
    elif isinstance(config, ProjectedSimplexVizConfig):
        cfg = config
    elif isinstance(config, DictConfig):
        from omegaconf import OmegaConf
        cfg = ProjectedSimplexVizConfig.from_dict(OmegaConf.to_container(config, resolve=True))
    elif isinstance(config, Mapping):
        cfg = ProjectedSimplexVizConfig.from_dict(config)
    else:
        cfg = ProjectedSimplexVizConfig()

    return {f.name: getattr(cfg, f.name) for f in fields(cfg)}


def plot_projected_simplex_grid(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    step: int,
    layer_name: str,
    factor_dims: list[int],
    factor_names: list[str] | None = None,
    component_groups: list[tuple[str, list[int]]] | None = None,
    config: Any = None,
    title: str | None = None,
) -> go.Figure:
    """Plot grid of (1,1,1)-projected belief simplex scatter plots for each 3-state factor.

    Args:
        y_true: Ground truth belief states, shape [n_samples, total_dim]
        y_pred: Predicted belief states, shape [n_samples, total_dim]
        step: Training step number
        layer_name: Name of the layer being visualized
        factor_dims: Dimension of each factor (e.g., [2, 3, 3, 3])
        factor_names: Names for each factor (if None, uses "Factor i")
        component_groups: Component grouping for visual brackets (see belief_regression.py).
        config: Visualization configuration
        title: Optional custom title

    Returns:
        Plotly Figure with 2 x N grid (N = number of 3-state factors)
    """
    cfg = _coerce_config(config)

    if factor_names is None:
        factor_names = [f"Factor {i}" for i in range(len(factor_dims))]

    # Find 3-state factors and their offsets
    # Also build col_remap: original factor index → simplex column index
    simplex_factors = []  # list of (name, offset)
    col_remap: dict[int, int] = {}
    offset = 0
    for i, dim in enumerate(factor_dims):
        if dim == 3:
            col_remap[i] = len(simplex_factors)
            simplex_factors.append((factor_names[i], offset))
        offset += dim

    if not simplex_factors:
        raise ValueError(f"No 3-state factors found in factor_dims={factor_dims}")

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
        title = f"Projected Simplex - {layer_name} - Step {step}"

    subplot_titles = []
    for name, _ in simplex_factors:
        subplot_titles.append(f"Ground Truth ({name})")
    for name, _ in simplex_factors:
        subplot_titles.append(f"Predicted ({name})")

    fig = make_subplots(
        rows=2,
        cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.10,
    )

    marker_size = cfg["marker_size"]
    marker_opacity = cfg["marker_opacity"]

    for col_idx, (name, start) in enumerate(simplex_factors):
        # Extract 3D beliefs for this factor
        true_3d = y_true[:, start:start + 3]
        pred_3d = y_pred[:, start:start + 3]

        # Per-factor coloring from ground truth
        colors = _compute_simplex_colors(true_3d)

        # Project to 2D
        gt_e1, gt_e2 = _project_simplex_2d(true_3d)
        pred_e1, pred_e2 = _project_simplex_2d(pred_3d)

        marker_kwargs = dict(size=marker_size, color=colors, opacity=marker_opacity)

        # Row 1: Ground truth
        fig.add_trace(
            go.Scatter(
                x=gt_e1, y=gt_e2, mode="markers",
                marker=marker_kwargs, showlegend=False,
                hovertemplate="e1: %{x:.3f}<br>e2: %{y:.3f}<extra></extra>",
            ),
            row=1, col=col_idx + 1,
        )

        # Row 2: Predicted
        fig.add_trace(
            go.Scatter(
                x=pred_e1, y=pred_e2, mode="markers",
                marker=marker_kwargs, showlegend=False,
                hovertemplate="e1: %{x:.3f}<br>e2: %{y:.3f}<extra></extra>",
            ),
            row=2, col=col_idx + 1,
        )

        # Consistent axis ranges across GT and predicted
        all_e1 = np.concatenate([gt_e1, pred_e1])
        all_e2 = np.concatenate([gt_e2, pred_e2])
        pad = 0.05
        e1_range = [float(all_e1.min()) - pad, float(all_e1.max()) + pad]
        e2_range = [float(all_e2.min()) - pad, float(all_e2.max()) + pad]

        for row in [1, 2]:
            fig.update_xaxes(
                title_text="e1", range=e1_range,
                row=row, col=col_idx + 1,
            )
            fig.update_yaxes(
                title_text="e2", range=e2_range,
                row=row, col=col_idx + 1,
            )

    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT),
        height=cfg["height"],
        width=max(cfg["width"], 500 * n_cols),
        showlegend=False,
        margin=dict(l=60, r=20, t=100, b=60),
        font=DEFAULT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
    )

    # Add component group brackets above subplot titles
    if component_groups is not None:
        from visualization.belief_regression import _add_component_group_annotations
        _add_component_group_annotations(fig, component_groups, n_cols, col_remap=col_remap)
        fig.update_layout(margin=dict(l=60, r=20, t=140, b=60))

    fig._display_controls_meta = {
        "marker_size": marker_size,
        "marker_opacity": marker_opacity,
    }

    return fig


def write_projected_simplex_html(fig: go.Figure, path: str, include_plotlyjs: str = "cdn") -> None:
    """Write projected simplex figure to HTML with display controls."""
    html_content = fig.to_html(include_plotlyjs=include_plotlyjs, full_html=True)

    meta = getattr(fig, "_display_controls_meta", None)
    if meta:
        js = _DISPLAY_CONTROLS_JS
        js = js.replace("DEFAULT_SIZE", str(meta["marker_size"]))
        js = js.replace("DEFAULT_OPACITY", str(meta["marker_opacity"]))
        html_content = inject_slider_into_html(html_content, DISPLAY_CONTROLS_CSS, js)

    with open(path, "w") as f:
        f.write(html_content)


__all__ = ["plot_projected_simplex_grid", "write_projected_simplex_html"]
