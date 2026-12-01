"""Belief regression visualizations for training experiments.

Visualizes the quality of linear probes predicting belief states from model activations.
Shows side-by-side scatter plots of true vs predicted belief states, colored by belief values.
"""

from __future__ import annotations

import math
import re
import warnings
from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from omegaconf import DictConfig

from visualization._types import BeliefRegressionHistory
from visualization.configs import BeliefRegressionVizConfig
from visualization.styles import (
    TITLE_FONT,
    PAPER_BG,
    PLOT_BG,
    DEFAULT_FONT,
    DEFAULT_MARGIN,
    XAXIS_DEFAULTS,
    YAXIS_DEFAULTS,
)


def _empty_figure(title: str, reason: str) -> go.Figure:
    """Create an empty figure with an explanation message."""
    fig = go.Figure()
    fig.add_annotation(
        text=reason,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="gray"),
    )
    fig.update_layout(title=title)
    return fig


def _coerce_config(
    config: BeliefRegressionVizConfig | Mapping[str, Any] | DictConfig | None,
) -> BeliefRegressionVizConfig:
    """Coerce config to BeliefRegressionVizConfig."""
    if config is None:
        return BeliefRegressionVizConfig()
    if isinstance(config, BeliefRegressionVizConfig):
        return config
    return BeliefRegressionVizConfig.from_dict(config)


def _compute_rgb_colors(
    belief_values: np.ndarray,
    dim: int,
) -> list[str]:
    """Compute RGB colors from belief state values.

    Maps first 3 dimensions of belief states to RGB channels for continuous color variation.
    """
    n_samples = len(belief_values)

    if dim >= 3:
        # Use first 3 dimensions directly for RGB
        rgb_values = belief_values[:, :3].copy()
    elif dim == 2:
        # For 2D: use the two values for R and G, set B to inverse of R
        rgb_values = np.zeros((n_samples, 3))
        rgb_values[:, 0] = belief_values[:, 0]
        rgb_values[:, 1] = belief_values[:, 1]
        rgb_values[:, 2] = 1.0 - belief_values[:, 0]
    else:
        # For 1D: create gradient from value
        rgb_values = np.zeros((n_samples, 3))
        rgb_values[:, 0] = belief_values[:, 0]
        rgb_values[:, 1] = 0.5 * belief_values[:, 0]
        rgb_values[:, 2] = 1.0 - belief_values[:, 0]

    # Normalize each channel to [0, 1]
    for i in range(3):
        min_val = rgb_values[:, i].min()
        max_val = rgb_values[:, i].max()
        if max_val > min_val:
            rgb_values[:, i] = (rgb_values[:, i] - min_val) / (max_val - min_val)
        else:
            rgb_values[:, i] = 0.5

    # Convert to RGB strings
    colors = [
        f"rgb({int(rgb_values[i, 0] * 255)},{int(rgb_values[i, 1] * 255)},{int(rgb_values[i, 2] * 255)})"
        for i in range(n_samples)
    ]
    return colors


def plot_belief_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    step: int,
    layer_name: str,
    num_factors: int,
    overall_rmse: float,
    factor_rmse_scores: list[float],
    factor_dims: list[int] | None = None,
    config: BeliefRegressionVizConfig | Mapping[str, Any] | DictConfig | None = None,
    title: str | None = None,
    title_suffix: str = "",
    sample_indices: np.ndarray | None = None,
) -> go.Figure:
    """Plot belief regression results as side-by-side true vs predicted scatter plots.

    Creates a visualization showing how well a linear probe can predict belief states
    from model activations. Each factor gets a row with true (left) and predicted (right)
    belief state scatter plots.

    Args:
        y_true: Ground truth belief states, shape [n_samples, belief_dim]
        y_pred: Predicted belief states, shape [n_samples, belief_dim]
        step: Training step number
        layer_name: Name of the layer/target being visualized
        num_factors: Number of factors in the belief state
        overall_rmse: Overall RMSE across all dimensions
        factor_rmse_scores: Per-factor RMSE scores
        factor_dims: Per-factor dimensions (if None, assumes equal dims)
        config: Visualization configuration
        title: Optional custom title
        title_suffix: Optional suffix to append to title
        sample_indices: Optional indices to subsample for visualization

    Returns:
        Plotly Figure with the visualization
    """
    cfg = _coerce_config(config)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred must have same shape, got {y_true.shape} vs {y_pred.shape}")

    n_samples, belief_dim = y_true.shape

    # Handle factor dimensions - either provided or computed assuming equal dims
    if factor_dims is None:
        # Fallback: assume equal dimensions per factor
        dim_per_factor = belief_dim // num_factors
        factor_dims = [dim_per_factor] * num_factors

    # Subsample if needed
    if sample_indices is not None:
        y_true = y_true[sample_indices]
        y_pred = y_pred[sample_indices]
        n_samples = len(sample_indices)
    elif n_samples > cfg.max_samples:
        indices = np.random.choice(n_samples, cfg.max_samples, replace=False)
        y_true = y_true[indices]
        y_pred = y_pred[indices]
        n_samples = cfg.max_samples

    # Build title
    if title is None:
        title = f"Belief State Regression - {layer_name} - Step {step}"
        per_factor_rmse_text = ", ".join([f"F{i}: {rmse:.3f}" for i, rmse in enumerate(factor_rmse_scores)])
        title += f"<br><sup>Overall RMSE: {overall_rmse:.4f} | Per-factor RMSE: {per_factor_rmse_text}</sup>"
        if title_suffix:
            title += f"<br><sup>{title_suffix}</sup>"

    # Determine subplot configuration based on per-factor dimensions
    subplot_specs = []
    subplot_titles = []

    for factor_idx in range(num_factors):
        factor_dim = factor_dims[factor_idx]
        if factor_dim == 2:
            subplot_specs.append([{"type": "scatter"}, {"type": "scatter"}])
            subplot_titles.extend([f"Factor {factor_idx} - True", f"Factor {factor_idx} - Predicted"])
        elif factor_dim == 3:
            subplot_specs.append([{"type": "scatter3d"}, {"type": "scatter3d"}])
            subplot_titles.extend([f"Factor {factor_idx} - True", f"Factor {factor_idx} - Predicted"])
        else:
            # Use PCA to reduce to 3D for visualization (handles both 1D and >3D)
            subplot_specs.append([{"type": "scatter3d"}, {"type": "scatter3d"}])
            subplot_titles.extend([f"Factor {factor_idx} - True (PCA)", f"Factor {factor_idx} - Pred (PCA)"])

    # Create subplots with 2 columns - minimize spacing between columns
    fig = make_subplots(
        rows=num_factors,
        cols=2,
        subplot_titles=subplot_titles,
        specs=subplot_specs,
        horizontal_spacing=0.02,
        vertical_spacing=0.08,
        row_heights=[1] * num_factors,
        column_widths=[0.48, 0.48],
    )

    offset = 0
    for factor_idx in range(num_factors):
        factor_dim = factor_dims[factor_idx]
        start_idx = offset
        end_idx = offset + factor_dim
        offset = end_idx

        # Extract true and predicted beliefs for this factor
        true_factor = y_true[:, start_idx:end_idx]
        pred_factor = y_pred[:, start_idx:end_idx]

        # Apply PCA if needed for high-dimensional beliefs
        if factor_dim > 3 and cfg.use_pca_for_high_dim:
            from sklearn.decomposition import PCA

            pca = PCA(n_components=cfg.pca_components)
            # Fit on combined true and predicted to use same projection
            combined = np.vstack([true_factor, pred_factor])
            pca.fit(combined)
            true_factor = pca.transform(true_factor)
            pred_factor = pca.transform(pred_factor)
            dim = cfg.pca_components
        else:
            dim = factor_dim

        # Compute RGB colors from true belief state values
        colors = _compute_rgb_colors(true_factor, dim)

        if dim == 2:
            # 2D scatter plots
            fig.add_trace(
                go.Scatter(
                    x=true_factor[:, 0],
                    y=true_factor[:, 1],
                    mode="markers",
                    marker=dict(
                        size=cfg.marker_size,
                        color=colors,
                        opacity=cfg.marker_opacity,
                    ),
                    showlegend=False,
                    hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>",
                ),
                row=factor_idx + 1,
                col=1,
            )

            fig.add_trace(
                go.Scatter(
                    x=pred_factor[:, 0],
                    y=pred_factor[:, 1],
                    mode="markers",
                    marker=dict(
                        size=cfg.marker_size,
                        color=colors,  # Same colors for predicted
                        opacity=cfg.marker_opacity,
                    ),
                    showlegend=False,
                    hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>",
                ),
                row=factor_idx + 1,
                col=2,
            )

            # Update axes to have same range
            all_vals = np.concatenate([true_factor, pred_factor])
            x_range = [float(all_vals[:, 0].min() - 0.1), float(all_vals[:, 0].max() + 0.1)]
            y_range = [float(all_vals[:, 1].min() - 0.1), float(all_vals[:, 1].max() + 0.1)]

            fig.update_xaxes(range=x_range, row=factor_idx + 1, col=1)
            fig.update_xaxes(range=x_range, row=factor_idx + 1, col=2)
            fig.update_yaxes(range=y_range, row=factor_idx + 1, col=1)
            fig.update_yaxes(range=y_range, row=factor_idx + 1, col=2)

        else:  # dim >= 3
            # 3D scatter plots
            fig.add_trace(
                go.Scatter3d(
                    x=true_factor[:, 0],
                    y=true_factor[:, 1],
                    z=true_factor[:, 2],
                    mode="markers",
                    marker=dict(
                        size=cfg.marker_size,
                        color=colors,
                        opacity=cfg.marker_opacity,
                    ),
                    showlegend=False,
                    hovertemplate="(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
                ),
                row=factor_idx + 1,
                col=1,
            )

            fig.add_trace(
                go.Scatter3d(
                    x=pred_factor[:, 0],
                    y=pred_factor[:, 1],
                    z=pred_factor[:, 2],
                    mode="markers",
                    marker=dict(
                        size=cfg.marker_size,
                        color=colors,
                        opacity=cfg.marker_opacity,
                    ),
                    showlegend=False,
                    hovertemplate="(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
                ),
                row=factor_idx + 1,
                col=2,
            )

            # Update 3D axes to have same range
            all_vals = np.concatenate([true_factor, pred_factor])
            x_range = [float(all_vals[:, 0].min() - 0.1), float(all_vals[:, 0].max() + 0.1)]
            y_range = [float(all_vals[:, 1].min() - 0.1), float(all_vals[:, 1].max() + 0.1)]
            z_range = [float(all_vals[:, 2].min() - 0.1), float(all_vals[:, 2].max() + 0.1)]

            # Scene indices for 3D subplots
            scene_idx = factor_idx * 2 + 1
            for col_offset in range(2):
                scene_name = f"scene{scene_idx + col_offset}" if (scene_idx + col_offset) > 1 else "scene"
                fig.update_layout(
                    **{
                        scene_name: dict(
                            xaxis=dict(range=x_range),
                            yaxis=dict(range=y_range),
                            zaxis=dict(range=z_range),
                            aspectmode="cube",
                        )
                    }
                )

    # Calculate total height based on number of factors
    total_height = cfg.height_per_factor * num_factors

    # Update layout with archival styling
    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT),
        height=total_height,
        width=cfg.min_width,
        showlegend=False,
        margin=dict(l=20, r=20, t=120, b=20),
        font=DEFAULT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
    )

    return fig


def _add_component_group_annotations(
    fig: go.Figure,
    component_groups: list[tuple[str, list[int]]],
    num_columns: int,
    *,
    col_remap: dict[int, int] | None = None,
) -> None:
    """Add horizontal bracket + label annotations above column headers.

    Args:
        fig: Plotly figure to annotate.
        component_groups: List of (group_label, [factor_indices]).
        num_columns: Total number of columns in the subplot grid.
        col_remap: Optional mapping from original factor index to column index
            (used when only a subset of factors are shown, e.g. simplex plots).
    """
    bracket_y = 1.09
    label_y = 1.12
    inset = 0.01  # small padding inside bracket endpoints

    for group_label, factor_indices in component_groups:
        # Remap indices if needed (e.g. simplex plots only show 3-state factors)
        if col_remap is not None:
            col_indices = [col_remap[i] for i in factor_indices if i in col_remap]
            if not col_indices:
                continue
        else:
            col_indices = factor_indices

        x_start = min(col_indices) / num_columns + inset
        x_end = (max(col_indices) + 1) / num_columns - inset
        x_mid = (x_start + x_end) / 2

        # Horizontal bracket line
        fig.add_shape(
            type="line",
            xref="paper",
            yref="paper",
            x0=x_start,
            y0=bracket_y,
            x1=x_end,
            y1=bracket_y,
            line=dict(color="#666", width=2),
        )

        # Group label above bracket
        fig.add_annotation(
            text=f"<b>{group_label}</b>",
            xref="paper",
            yref="paper",
            x=x_mid,
            y=label_y,
            showarrow=False,
            font=dict(size=12, color="#444"),
            xanchor="center",
            yanchor="bottom",
        )


def _project_perpendicular(points: np.ndarray, eigvec: np.ndarray) -> np.ndarray:
    """Project points to 2D by keeping the eigvec direction and one perpendicular."""
    unit = eigvec / np.linalg.norm(eigvec)
    d = len(eigvec)
    V = np.eye(d)
    V[:, 0] = unit
    Q, _ = np.linalg.qr(V)
    return points @ Q[:, 1:]


def plot_belief_regression_grid(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    step: int,
    layer_name: str,
    num_factors: int,
    overall_rmse: float,
    factor_rmse_scores: list[float],
    factor_dims: list[int] | None = None,
    factor_names: list[str] | None = None,
    component_groups: list[tuple[str, list[int]]] | None = None,
    config: BeliefRegressionVizConfig | Mapping[str, Any] | DictConfig | None = None,
    title: str | None = None,
    title_suffix: str = "",
    sample_indices: np.ndarray | None = None,
    factor_eigvecs: list[np.ndarray] | None = None,
) -> go.Figure:
    """Plot belief regression as a 2-row grid: ground truth (top) vs predictions (bottom).

    Creates a compact visualization with:
    - Row 1: Ground truth belief states for each factor
    - Row 2: Predicted belief states for each factor
    - Columns: One per factor
    - Factor names as column headers (top row only)
    - Row labels ("True", "Predicted") on the right

    All plots are 2D scatter plots. For beliefs with >2 dimensions, PCA is used
    to project to 2D.

    Args:
        y_true: Ground truth belief states, shape [n_samples, belief_dim]
        y_pred: Predicted belief states, shape [n_samples, belief_dim]
        step: Training step number
        layer_name: Name of the layer/target being visualized
        num_factors: Number of factors in the belief state
        overall_rmse: Overall RMSE across all dimensions
        factor_rmse_scores: Per-factor RMSE scores
        factor_dims: Per-factor dimensions (if None, assumes equal dims)
        factor_names: Names for each factor (if None, uses "Factor 0", "Factor 1", etc.)
        component_groups: Component grouping for visual brackets, e.g.
            [("Mix", [0]), ("C0", [1]), ("C2 (factored)", [2, 3])].
            Each entry is (group_label, [factor_indices]).
        config: Visualization configuration
        title: Optional custom title
        title_suffix: Optional suffix to append to title
        sample_indices: Optional indices to subsample for visualization

    Returns:
        Plotly Figure with the 2-row grid visualization
    """
    cfg = _coerce_config(config)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred must have same shape, got {y_true.shape} vs {y_pred.shape}")

    n_samples, belief_dim = y_true.shape

    # Handle factor dimensions
    if factor_dims is None:
        dim_per_factor = belief_dim // num_factors
        factor_dims = [dim_per_factor] * num_factors

    # Handle factor names
    if factor_names is None:
        factor_names = [f"Factor {i}" for i in range(num_factors)]

    # Subsample if needed
    if sample_indices is not None:
        y_true = y_true[sample_indices]
        y_pred = y_pred[sample_indices]
        n_samples = len(sample_indices)
    elif n_samples > cfg.max_samples:
        indices = np.random.choice(n_samples, cfg.max_samples, replace=False)
        y_true = y_true[indices]
        y_pred = y_pred[indices]
        n_samples = cfg.max_samples

    # Build title
    if title is None:
        title = f"Belief State Regression - {layer_name} - Step {step}"
        per_factor_rmse_text = ", ".join([f"F{i}: {rmse:.3f}" for i, rmse in enumerate(factor_rmse_scores)])
        title += f"<br><sup>Overall RMSE: {overall_rmse:.4f} | Per-factor RMSE: {per_factor_rmse_text}</sup>"
        if title_suffix:
            title += f"<br><sup>{title_suffix}</sup>"

    # Wrap to multiple lines if many factors (max 8 per line)
    max_cols = min(num_factors, 8)
    n_lines = math.ceil(num_factors / max_cols)
    n_total_rows = 2 * n_lines
    n_total_cols = max_cols

    fig = make_subplots(
        rows=n_total_rows,
        cols=n_total_cols,
        horizontal_spacing=0.02,
        vertical_spacing=0.04,
    )

    # Process each factor
    offset = 0
    for factor_idx in range(num_factors):
        line = factor_idx // max_cols
        col_in_line = factor_idx % max_cols
        true_row = 2 * line + 1
        pred_row = 2 * line + 2
        col = col_in_line + 1
        factor_dim = factor_dims[factor_idx]
        start_idx = offset
        end_idx = offset + factor_dim
        offset = end_idx

        # Extract true and predicted beliefs for this factor
        true_factor = y_true[:, start_idx:end_idx]
        pred_factor = y_pred[:, start_idx:end_idx]

        # Project to 2D if needed
        if factor_dim > 2:
            ev = factor_eigvecs[factor_idx] if (factor_eigvecs and factor_idx < len(factor_eigvecs)) else None
            if ev is not None and len(ev) == factor_dim:
                true_factor_2d = _project_perpendicular(true_factor, ev)
                pred_factor_2d = _project_perpendicular(pred_factor, ev)
            else:
                from sklearn.decomposition import PCA
                pca = PCA(n_components=2)
                combined = np.vstack([true_factor, pred_factor])
                pca.fit(combined)
                true_factor_2d = pca.transform(true_factor)
                pred_factor_2d = pca.transform(pred_factor)
        elif factor_dim == 1:
            # For 1D, use the value as x and zeros as y
            true_factor_2d = np.column_stack([true_factor, np.zeros(n_samples)])
            pred_factor_2d = np.column_stack([pred_factor, np.zeros(n_samples)])
        else:
            true_factor_2d = true_factor
            pred_factor_2d = pred_factor

        # Compute RGB colors from true belief state values (use 2D projected values)
        colors = _compute_rgb_colors(true_factor_2d, 2)

        # Compute axis ranges to keep both plots aligned
        all_x = np.concatenate([true_factor_2d[:, 0], pred_factor_2d[:, 0]])
        all_y = np.concatenate([true_factor_2d[:, 1], pred_factor_2d[:, 1]])
        x_range = [float(all_x.min() - 0.05), float(all_x.max() + 0.05)]
        y_range = [float(all_y.min() - 0.05), float(all_y.max() + 0.05)]

        # Row 1 (of this line): Ground truth
        fig.add_trace(
            go.Scatter(
                x=true_factor_2d[:, 0],
                y=true_factor_2d[:, 1],
                mode="markers",
                marker=dict(
                    size=cfg.marker_size,
                    color=colors,
                    opacity=cfg.marker_opacity,
                ),
                showlegend=False,
                hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>",
            ),
            row=true_row,
            col=col,
        )

        # Row 2 (of this line): Predictions (same colors as ground truth for correspondence)
        fig.add_trace(
            go.Scatter(
                x=pred_factor_2d[:, 0],
                y=pred_factor_2d[:, 1],
                mode="markers",
                marker=dict(
                    size=cfg.marker_size,
                    color=colors,
                    opacity=cfg.marker_opacity,
                ),
                showlegend=False,
                hovertemplate="(%{x:.3f}, %{y:.3f})<extra></extra>",
            ),
            row=pred_row,
            col=col,
        )

        # Set same axis ranges for both rows, hide grid and ticks
        for row in [true_row, pred_row]:
            fig.update_xaxes(
                range=x_range,
                row=row,
                col=col,
                showgrid=False,
                showticklabels=False,
                zeroline=False,
            )
            fig.update_yaxes(
                range=y_range,
                row=row,
                col=col,
                showgrid=False,
                showticklabels=False,
                zeroline=False,
            )

    # Calculate dimensions
    total_width = max(cfg.width_per_factor * n_total_cols, cfg.min_width)
    total_height = cfg.height_per_factor * n_lines

    # Build opacity toggle (restyle dropdown)
    n_traces = 2 * num_factors
    opacity_buttons = [
        dict(
            label=str(alpha),
            method="restyle",
            args=[{"marker.opacity": [alpha] * n_traces}],
        )
        for alpha in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    ]
    # Find the button closest to the config default opacity
    default_alpha = cfg.marker_opacity
    active_idx = min(range(len(opacity_buttons)),
                     key=lambda i: abs([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0][i] - default_alpha))

    # Apply styling - extra top margin for title spacing
    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT),
        height=total_height,
        width=total_width,
        showlegend=False,
        margin=dict(l=80, r=40, t=140, b=40),
        font=DEFAULT_FONT,
        plot_bgcolor=PAPER_BG,  # Match background for cleaner look
        paper_bgcolor=PAPER_BG,
        updatemenus=[dict(
            type="dropdown",
            direction="right",
            x=0.0,
            xanchor="left",
            y=-0.08,
            yanchor="top",
            buttons=opacity_buttons,
            showactive=True,
            active=active_idx,
        )],
        annotations=[dict(
            text="Opacity:",
            x=-0.01,
            xref="paper",
            y=-0.07,
            yref="paper",
            showarrow=False,
            xanchor="right",
            font=dict(size=12),
        )],
    )

    # Add factor names as column headers above each subplot
    for factor_idx, name in enumerate(factor_names):
        col_in_line = factor_idx % max_cols
        line = factor_idx // max_cols
        x_pos = (col_in_line + 0.5) / n_total_cols
        # Just above the top row of this line; offset shrinks for multi-line layouts
        y_pos = 1.0 - (2.0 * line) / n_total_rows + 0.03 / max(n_lines, 1)
        fig.add_annotation(
            text=f"F{factor_idx} - {name}",
            xref="paper",
            yref="paper",
            x=x_pos,
            y=y_pos,
            showarrow=False,
            font=dict(size=14, color="#333"),
            xanchor="center",
            yanchor="bottom",
        )

    # Add row labels on the left side (vertical, larger font) — one pair per line
    for line in range(n_lines):
        gt_y = 1.0 - (2 * line + 0.5) / n_total_rows
        pred_y = 1.0 - (2 * line + 1.5) / n_total_rows
        fig.add_annotation(
            text="Ground Truth",
            xref="paper",
            yref="paper",
            x=-0.02,
            y=gt_y,
            showarrow=False,
            font=dict(size=16, color="#555"),
            xanchor="center",
            yanchor="middle",
            textangle=-90,
        )
        fig.add_annotation(
            text="Prediction",
            xref="paper",
            yref="paper",
            x=-0.02,
            y=pred_y,
            showarrow=False,
            font=dict(size=16, color="#555"),
            xanchor="center",
            yanchor="middle",
            textangle=-90,
        )

    # Add component group brackets above factor headers (single-line layouts only)
    if component_groups is not None and n_lines == 1:
        _add_component_group_annotations(fig, component_groups, num_factors)
        # Increase top margin for the extra annotation row
        fig.update_layout(margin=dict(l=80, r=40, t=180, b=40))

    return fig


def write_belief_regression_html(
    fig: go.Figure,
    path: str,
    include_plotlyjs: str = "cdn",
) -> None:
    """Write belief regression figure to HTML file.

    Args:
        fig: Plotly figure to save
        path: Output file path
        include_plotlyjs: How to include Plotly.js ("cdn", "directory", True for inline)
    """
    html_content = fig.to_html(include_plotlyjs=include_plotlyjs, full_html=True)
    with open(path, "w") as f:
        f.write(html_content)


# Regex patterns for parsing belief regression scalar metrics
_OVERALL_RMSE_RE = re.compile(r"^(?P<analysis>[^/]+)/(?P<layer>.+)/eval_overall_rmse$")
_FACTOR_RMSE_RE = re.compile(r"^(?P<analysis>[^/]+)/(?P<layer>.+)/eval_factor_(?P<index>\d+)_rmse$")


def update_belief_regression_history_from_scalars(
    history: BeliefRegressionHistory,
    scalars: Mapping[str, float],
    *,
    step: int,
    analysis_name: str = "belief_regression",
) -> None:
    """Update belief regression history dict from namespaced scalar metrics.

    Parses scalar keys like:
    - 'belief_regression/layer_0/eval_overall_rmse'
    - 'belief_regression/layer_0/eval_factor_0_rmse'

    Args:
        history: Dict to update in-place, maps layer names to list of history entries
        scalars: Scalar metrics from activation analysis
        step: Current training step
        analysis_name: Prefix for the analysis (default: "belief_regression")
    """
    prefix = f"{analysis_name}/"

    # Collect metrics by layer
    by_layer: dict[str, dict[str, Any]] = {}

    for key, value in scalars.items():
        if not key.startswith(prefix):
            continue

        # Try overall RMSE
        match = _OVERALL_RMSE_RE.match(key)
        if match and match.group("analysis") == analysis_name:
            layer = match.group("layer")
            by_layer.setdefault(layer, {})["overall_rmse"] = float(value)
            continue

        # Try per-factor RMSE
        match = _FACTOR_RMSE_RE.match(key)
        if match and match.group("analysis") == analysis_name:
            layer = match.group("layer")
            index = int(match.group("index"))
            by_layer.setdefault(layer, {}).setdefault("factor_rmse", {})[index] = float(value)
            continue

    # Build history entries for each layer
    for layer, metrics in by_layer.items():
        if "overall_rmse" not in metrics:
            warnings.warn(
                f"Incomplete belief regression metrics for layer '{layer}' at step {step}",
                UserWarning,
                stacklevel=2,
            )
            continue

        # Convert indexed dicts to ordered lists
        factor_rmse_dict = metrics.get("factor_rmse", {})

        if not factor_rmse_dict:
            # No per-factor metrics, skip
            continue

        max_factor_idx = max(factor_rmse_dict.keys())
        factor_rmse_scores = [factor_rmse_dict.get(i, 0.0) for i in range(max_factor_idx + 1)]

        entry = {
            "step": step,
            "overall_rmse": metrics["overall_rmse"],
            "factor_rmse_scores": factor_rmse_scores,
            "num_factors": max_factor_idx + 1,
        }

        history.setdefault(layer, []).append(entry)


__all__ = [
    "plot_belief_regression",
    "plot_belief_regression_grid",
    "write_belief_regression_html",
    "update_belief_regression_history_from_scalars",
]
