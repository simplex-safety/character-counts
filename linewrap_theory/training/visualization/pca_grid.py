"""PCA 2x2 grid visualization for 3D scatter plots of PC combinations."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from visualization.styles import TITLE_FONT, apply_default_layout

PC_COMBINATIONS = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]

# Process-aware colors: red shades for process 1 (states 0-2), blue shades for process 2 (states 3-5)
STATE_COLORS = {
    0: "#ff6666",  # light red
    1: "#cc0000",  # medium red
    2: "#800000",  # dark red
    3: "#6666ff",  # light blue
    4: "#0000cc",  # medium blue
    5: "#000080",  # dark blue
}

STATE_NAMES = {
    0: "State 0 (P1)",
    1: "State 1 (P1)",
    2: "State 2 (P1)",
    3: "State 3 (P2)",
    4: "State 4 (P2)",
    5: "State 5 (P2)",
}


def plot_pca_grid(
    pca_projections: np.ndarray,
    belief_states: np.ndarray,
    layer_name: str,
    *,
    color_mode_arrays: dict[str, tuple[np.ndarray, str]] | None = None,
    max_samples: int = 5000,
    width: int = 1200,
    height: int = 1000,
    marker_size: int = 3,
    opacity: float = 0.7,
) -> go.Figure:
    """Create 2x2 grid of 3D PCA scatter plots.

    Args:
        pca_projections: Array of shape (samples, components) with PCA projections.
        belief_states: Array of shape (samples, states) with belief state probabilities.
        layer_name: Name of the layer for the title.
        color_mode_arrays: If provided, a dict mapping mode name to (color_array, colorscale).
            Enables a dropdown toggle between color modes. If None, uses hardcoded 6-state colors.
        max_samples: Maximum number of points to plot. Subsamples if exceeded.
        width: Figure width in pixels.
        height: Figure height in pixels.
        marker_size: Size of scatter markers.
        opacity: Marker opacity.

    Returns:
        Plotly Figure with 2x2 grid of 3D scatter plots.
    """
    # Subsample to cap file size
    n_total = pca_projections.shape[0]
    if n_total > max_samples:
        idx = np.random.choice(n_total, max_samples, replace=False)
        pca_projections = pca_projections[idx]
        if belief_states is not None and not isinstance(belief_states, dict):
            if belief_states.ndim == 3:
                belief_states_flat = belief_states.reshape(-1, belief_states.shape[-1])
            else:
                belief_states_flat = belief_states
            if belief_states_flat.shape[0] == n_total:
                belief_states = belief_states_flat[idx]
        if color_mode_arrays is not None:
            color_mode_arrays = {
                name: (np.asarray(arr).flatten()[idx], scale)
                for name, (arr, scale) in color_mode_arrays.items()
            }
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[
            [{"type": "scene"}, {"type": "scene"}],
            [{"type": "scene"}, {"type": "scene"}],
        ],
        subplot_titles=[f"PC{a}-PC{b}-PC{c}" for a, b, c in PC_COMBINATIONS],
        horizontal_spacing=0.05,
        vertical_spacing=0.08,
    )

    if color_mode_arrays is not None:
        # Continuous color mode with dropdown toggle.
        # Add 4 traces (one per subplot) with the default (first) mode's colors.
        # Restyle buttons swap marker.color + marker.colorscale — x/y/z stored only once.
        first_name, (first_arr, first_scale) = next(iter(color_mode_arrays.items()))
        first_arr = np.asarray(first_arr).flatten()
        # A mode whose array holds strings (object/unicode dtype) is RAW per-point CSS colors
        # (e.g. the Eric 2D hsl colormap): no colorscale, no colorbar.
        first_raw = first_arr.dtype.kind in ("U", "S", "O")
        first_colors = first_arr.tolist()

        for idx, (a, b, c) in enumerate(PC_COMBINATIONS):
            row, col = divmod(idx, 2)
            show = (idx == 0) and not first_raw
            marker = dict(color=first_colors, size=marker_size, opacity=opacity, showscale=show)
            if not first_raw:
                marker["colorscale"] = first_scale
                if idx == 0:
                    marker["colorbar"] = dict(title=first_name, len=0.5)
            fig.add_trace(
                go.Scatter3d(
                    x=pca_projections[:, a],
                    y=pca_projections[:, b],
                    z=pca_projections[:, c],
                    mode="markers",
                    marker=marker,
                    showlegend=False,
                    hovertemplate=(
                        f"PC{a}: %{{x:.3f}}<br>"
                        f"PC{b}: %{{y:.3f}}<br>"
                        f"PC{c}: %{{z:.3f}}<extra></extra>"
                    ),
                ),
                row=row + 1,
                col=col + 1,
            )

        # Restyle buttons: swap color (+ colorscale/showscale) for all 4 traces. Raw-color modes
        # (string arrays) hide the colorbar; continuous modes show it on the first subplot only.
        buttons = []
        for mode_name, (color_arr, colorscale) in color_mode_arrays.items():
            arr = np.asarray(color_arr).flatten()
            color_list = arr.tolist()
            if arr.dtype.kind in ("U", "S", "O"):
                args = {"marker.color": [color_list] * 4, "marker.showscale": [False] * 4}
            else:
                args = {
                    "marker.color": [color_list] * 4,
                    "marker.colorscale": [colorscale] * 4,
                    "marker.showscale": [True, False, False, False],
                    "marker.colorbar.title.text": [mode_name] * 4,
                }
            buttons.append(dict(label=mode_name, method="restyle", args=[args]))

        fig.update_layout(
            updatemenus=[dict(
                type="dropdown",
                direction="down",
                x=0.01,
                xanchor="left",
                y=1.05,
                yanchor="top",
                buttons=buttons,
                showactive=True,
            )]
        )
        legend_kwargs = {}

    else:
        # Legacy 6-state discrete coloring
        if belief_states.ndim == 3:
            belief_states = belief_states.reshape(-1, belief_states.shape[-1])
        state_idx = belief_states.argmax(axis=-1).flatten()  # 0-5

        for state in range(6):
            mask = state_idx == state
            if not mask.any():
                continue

            for idx, (a, b, c) in enumerate(PC_COMBINATIONS):
                row, col = divmod(idx, 2)

                fig.add_trace(
                    go.Scatter3d(
                        x=pca_projections[mask, a],
                        y=pca_projections[mask, b],
                        z=pca_projections[mask, c],
                        mode="markers",
                        marker=dict(
                            color=STATE_COLORS[state],
                            size=marker_size,
                            opacity=opacity,
                        ),
                        name=STATE_NAMES[state],
                        legendgroup=f"state_{state}",
                        showlegend=(idx == 0),
                        hovertemplate=(
                            f"State: {STATE_NAMES[state]}<br>"
                            f"PC{a}: %{{x:.3f}}<br>"
                            f"PC{b}: %{{y:.3f}}<br>"
                            f"PC{c}: %{{z:.3f}}<extra></extra>"
                        ),
                    ),
                    row=row + 1,
                    col=col + 1,
                )

        legend_kwargs = dict(
            legend_title_text="Hidden State",
            legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        )

    # Configure each 3D scene
    for idx, (a, b, c) in enumerate(PC_COMBINATIONS):
        scene_name = f"scene{idx + 1}" if idx > 0 else "scene"
        fig.update_layout(
            **{
                scene_name: dict(
                    xaxis_title=f"PC{a}",
                    yaxis_title=f"PC{b}",
                    zaxis_title=f"PC{c}",
                    aspectmode="cube",
                )
            }
        )

    title = f"PCA Projections - {layer_name}"
    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT),
        width=width,
        height=height,
        **legend_kwargs,
    )

    return fig


def write_pca_grid_html(fig: go.Figure, path: str, include_plotlyjs: str = "cdn") -> None:
    """Write PCA grid figure to HTML file."""
    html_content = fig.to_html(include_plotlyjs=include_plotlyjs, full_html=True)
    with open(path, "w") as f:
        f.write(html_content)


__all__ = ["plot_pca_grid", "write_pca_grid_html", "PC_COMBINATIONS", "STATE_COLORS"]
