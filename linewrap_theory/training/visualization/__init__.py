"""Bespoke training visualizations for CEV, belief simplex, projected simplex,
belief regression, orthogonality, and PCA grids."""

from visualization._types import (
    CEVHistory,
    GroupedCEVHistory,
    BeliefRegressionHistory,
    OrthogonalityHistory,
)
from visualization.configs import (
    CEVVizConfig,
    BeliefRegressionVizConfig,
    BeliefSimplexVizConfig,
    ProjectedSimplexVizConfig,
    OrthogonalityVizConfig,
    GlobalPcaRegressionVizConfig,
    VisualizationConfig,
)
from visualization.cev import (
    plot_cev_over_training,
    update_cev_history,
    write_cev_html,
)
from visualization.grouped_cev import (
    compute_grouped_cev,
    extract_component_probs_6d,
    update_grouped_cev_history,
)
from visualization.belief_simplex import (
    plot_belief_simplex_grid,
    write_belief_simplex_html,
)
from visualization.projected_simplex import (
    plot_projected_simplex_grid,
    write_projected_simplex_html,
)
from visualization.belief_regression import (
    plot_belief_regression_grid,
)
from visualization.orthogonality import (
    plot_orthogonality_spectrum,
    plot_orthogonality_heatmap,
    plot_orthogonality_matrix,
)
from visualization.pca_grid import (
    plot_pca_grid,
    write_pca_grid_html,
)
from visualization.belief_regression import write_belief_regression_html
from visualization.global_pca_regression import (
    plot_global_pca_regression,
    write_global_pca_regression_html,
)

__all__ = [
    "CEVHistory",
    "GroupedCEVHistory",
    "BeliefRegressionHistory",
    "OrthogonalityHistory",
    "CEVVizConfig",
    "BeliefRegressionVizConfig",
    "BeliefSimplexVizConfig",
    "ProjectedSimplexVizConfig",
    "OrthogonalityVizConfig",
    "VisualizationConfig",
    "plot_cev_over_training",
    "update_cev_history",
    "write_cev_html",
    "compute_grouped_cev",
    "extract_component_probs_6d",
    "update_grouped_cev_history",
    "plot_belief_simplex_grid",
    "write_belief_simplex_html",
    "plot_projected_simplex_grid",
    "write_projected_simplex_html",
    "plot_belief_regression_grid",
    "write_belief_regression_html",
    "plot_orthogonality_spectrum",
    "plot_orthogonality_heatmap",
    "plot_orthogonality_matrix",
    "plot_pca_grid",
    "write_pca_grid_html",
    "GlobalPcaRegressionVizConfig",
    "plot_global_pca_regression",
    "write_global_pca_regression_html",
]
