"""Global (component-agnostic) PCA regression visualization.

Treats the entire concatenated belief vector as one object instead of splitting
it per component/factor. Fits PCA on the ground-truth belief manifold, then
projects both ground truth and the linear-probe prediction into that shared
basis. Renders a 2-row x 2-col grid of 3D scatters:

              PC1-3 cube            PC4-6 cube
  Ground truth  [y_true]              [y_true]
  Regression    [y_pred]              [y_pred]

Both rows share the ground-truth PCA basis, so "regression lands where truth
is" is the success criterion. Coloring is a single per-sample scalar (default:
entropy over component beliefs), which scales to any number of components.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from visualization.styles import TITLE_FONT, PAPER_BG, PLOT_BG, DEFAULT_FONT


def _pca_fit(x: np.ndarray, n_pcs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit PCA on x (n_samples, dim). Returns (mean, components[n_pcs, dim], var_ratio[n_pcs])."""
    mean = x.mean(axis=0)
    xc = x - mean
    # SVD on centered data; rows of Vt are principal axes.
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(n_pcs, vt.shape[0])
    var = (s ** 2)
    total = var.sum()
    var_ratio = (var[:k] / total) if total > 0 else np.zeros(k)
    return mean, vt[:k], var_ratio


def plot_global_pca_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    layer_name: str,
    step: int,
    color_array: np.ndarray | None = None,
    color_label: str = "Component entropy",
    colorscale: str = "Viridis",
    n_pcs: int = 6,
    max_samples: int = 4000,
    marker_size: int = 2,
    marker_opacity: float = 0.6,
    width: int = 1100,
    height: int = 900,
) -> go.Figure:
    """Build the 2x2 (ground truth / regression) x (PC1-3 / PC4-6) 3D scatter grid.

    Args:
        y_true: Ground-truth belief vectors, shape (n_samples, dim).
        y_pred: Linear-probe predicted beliefs, same shape as y_true.
        layer_name: Layer label for the title.
        step: Training step for the title.
        color_array: Optional per-sample scalar (n_samples,) for marker color.
        color_label: Colorbar title.
        colorscale: Plotly colorscale name.
        n_pcs: Number of ground-truth PCs to fit (6 → two cubes).
        max_samples: Subsample cap for rendering performance.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.shape[0]

    color = None
    if color_array is not None:
        color_array = np.asarray(color_array).reshape(-1)
        if color_array.shape[0] == n:
            color = color_array

    # Subsample for rendering.
    if n > max_samples:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_samples, replace=False)
        y_true = y_true[idx]
        y_pred = y_pred[idx]
        if color is not None:
            color = color[idx]

    mean, comps, var_ratio = _pca_fit(y_true, n_pcs)
    # Project both into the ground-truth basis.
    true_pc = (y_true - mean) @ comps.T
    pred_pc = (y_pred - mean) @ comps.T
    avail = comps.shape[0]

    # Column triples: (0,1,2) and (3,4,5) when available.
    triples = []
    labels = []
    if avail >= 3:
        triples.append((0, 1, 2))
        labels.append(f"PC1-3 ({100 * var_ratio[:3].sum():.0f}% var)")
    if avail >= 6:
        triples.append((3, 4, 5))
        labels.append(f"PC4-6 ({100 * var_ratio[3:6].sum():.0f}% var)")
    if not triples:
        # Degenerate: fewer than 3 PCs. Pad with zeros to still render a cube.
        triples.append((0, min(1, avail - 1), min(2, avail - 1)))
        labels.append("PCs")

    n_cols = len(triples)
    row_titles = ["Ground truth", "Regression"]
    subplot_titles = []
    for r in row_titles:
        for lab in labels:
            subplot_titles.append(f"{r} — {lab}")

    specs = [[{"type": "scene"} for _ in range(n_cols)] for _ in range(2)]
    fig = make_subplots(rows=2, cols=n_cols, specs=specs, subplot_titles=subplot_titles,
                        horizontal_spacing=0.04, vertical_spacing=0.06)

    def _cube(proj: np.ndarray, ijk: tuple[int, int, int], showscale: bool):
        i, j, k = ijk
        marker = dict(size=marker_size, opacity=marker_opacity)
        if color is not None:
            marker.update(color=color, colorscale=colorscale, showscale=showscale,
                          colorbar=dict(title=color_label, x=1.02) if showscale else None)
        else:
            marker.update(color="#3a7ca5")
        return go.Scatter3d(
            x=proj[:, i], y=proj[:, j], z=proj[:, k],
            mode="markers", marker=marker, showlegend=False,
            hovertemplate="%{x:.3f}<br>%{y:.3f}<br>%{z:.3f}<extra></extra>",
        )

    for row, proj in ((1, true_pc), (2, pred_pc)):
        for col, ijk in enumerate(triples, start=1):
            showscale = (row == 1 and col == n_cols and color is not None)
            fig.add_trace(_cube(proj, ijk, showscale), row=row, col=col)

    fig.update_layout(
        title=dict(text=f"Global belief PCA — true vs regression — {layer_name} (step {step})",
                   font=TITLE_FONT),
        font=DEFAULT_FONT, paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        width=width, height=height, margin=dict(l=10, r=90, t=70, b=10),
    )
    # Hide tick labels on all 3D scenes for a cleaner look.
    for scene_key in [k for k in fig.layout if k.startswith("scene")]:
        fig.layout[scene_key].update(
            xaxis=dict(showticklabels=False, title=""),
            yaxis=dict(showticklabels=False, title=""),
            zaxis=dict(showticklabels=False, title=""),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.3)),
        )
    return fig


def write_global_pca_regression_html(fig: go.Figure, path: str, include_plotlyjs: str = "cdn") -> None:
    """Write the global PCA regression figure to an HTML file."""
    html_content = fig.to_html(include_plotlyjs=include_plotlyjs, full_html=True)
    with open(path, "w") as f:
        f.write(html_content)


__all__ = ["plot_global_pca_regression", "write_global_pca_regression_html"]
