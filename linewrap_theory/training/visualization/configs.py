"""Configuration dataclasses for bespoke training visualizations."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Mapping

from omegaconf import DictConfig, OmegaConf

from visualization.styles import (
    DEFAULT_COLORSCALE,
    DEFAULT_HEIGHT,
    DEFAULT_LINE_OPACITY,
    DEFAULT_LINE_WIDTH,
    DEFAULT_WIDTH,
)


def _to_dict(cfg: Mapping[str, Any] | DictConfig | None) -> dict[str, Any] | None:
    if cfg is None:
        return None
    if isinstance(cfg, DictConfig):
        container = OmegaConf.to_container(cfg, resolve=True)
        return container if isinstance(container, dict) else None
    if isinstance(cfg, dict):
        return cfg
    return dict(cfg)


@dataclass(frozen=True)
class CEVVizConfig:
    enabled: bool = True
    colorscale: str = DEFAULT_COLORSCALE
    history_window: int | None = None
    max_components: int | None = 15
    convergence_threshold: float = 0.7

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    show_rangeslider: bool = False

    line_width: float = DEFAULT_LINE_WIDTH
    line_opacity: float = DEFAULT_LINE_OPACITY

    y_range: tuple[float, float] = (0.0, 1.0)
    x_label: str = "Number of Components"
    y_label: str = "Cumulative Explained Variance"
    colorbar_title: str = "Training Step"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "CEVVizConfig":
        raw = _to_dict(d) or {}
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class BeliefRegressionVizConfig:
    """Configuration for belief regression visualization."""

    enabled: bool = True
    colorscale: str = DEFAULT_COLORSCALE

    # Plot dimensions
    width_per_factor: int = 200  # Width per factor column
    min_width: int = 800
    height_per_factor: int = 600  # Total height for 2-row grid

    # Scatter plot styling
    marker_size: int = 4
    marker_opacity: float = 0.7

    # Maximum samples to visualize (for performance)
    max_samples: int = 200

    # Whether to use PCA for high-dimensional belief states (>3D)
    use_pca_for_high_dim: bool = True
    pca_components: int = 3

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "BeliefRegressionVizConfig":
        raw = _to_dict(d) or {}
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class BeliefSimplexVizConfig:
    """Configuration for belief simplex visualization (2x2 grid of 3D scatter plots)."""

    enabled: bool = True

    # Plot dimensions
    width: int = 1000
    height: int = 900

    # Scatter plot styling
    marker_size: int = 3
    marker_opacity: float = 0.7

    # Maximum samples to visualize (for performance)
    max_samples: int = 2000

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "BeliefSimplexVizConfig":
        raw = _to_dict(d) or {}
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class ProjectedSimplexVizConfig:
    """Configuration for (1,1,1)-projected simplex visualization (2x2 grid of 2D scatter plots)."""

    enabled: bool = True

    # Plot dimensions
    width: int = 1000
    height: int = 800

    # Scatter plot styling
    marker_size: int = 3
    marker_opacity: float = 0.7

    # Maximum samples to visualize (for performance)
    max_samples: int = 2000

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "ProjectedSimplexVizConfig":
        raw = _to_dict(d) or {}
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class OrthogonalityVizConfig:
    """Configuration for orthogonality visualization."""

    enabled: bool = True

    # Colorscales
    spectrum_colorscale: str = DEFAULT_COLORSCALE  # For spectrum plot lines (by step)
    heatmap_colorscale: str = "RdBu_r"  # Diverging: blue=orthogonal, red=aligned

    # Spectrum plot dimensions
    spectrum_width: int = DEFAULT_WIDTH
    spectrum_height: int = DEFAULT_HEIGHT
    spectrum_height_per_pair: int = 300  # Height per factor pair subplot

    # Heatmap dimensions
    heatmap_width: int = 800
    heatmap_height: int = 500

    # Matrix snapshot dimensions
    matrix_width: int = 500
    matrix_height: int = 450

    # Line styling for spectrum plot
    line_width: float = DEFAULT_LINE_WIDTH
    line_opacity: float = DEFAULT_LINE_OPACITY

    # Reference lines
    show_reference_line: bool = True
    reference_line_value: float = 0.5  # Threshold for "moderate" overlap

    # History window (None = show all)
    history_window: int | None = None

    # Which overlap metric to use in heatmaps: "overlap" (mean sv²) or "mean_sv" (mean sv)
    heatmap_metric: str = "mean_sv"

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "OrthogonalityVizConfig":
        raw = _to_dict(d) or {}
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class GlobalPcaRegressionVizConfig:
    """Global (component-agnostic) PCA of the full belief vector, true vs regression.

    Fits PCA on the concatenated ground-truth belief manifold and projects both
    ground truth and the linear-probe prediction into that shared basis. Renders a
    2-row (ground truth / regression) x 2-col (PC1-3 / PC4-6) grid of 3D scatters.
    """

    enabled: bool = True
    n_pcs: int = 6
    max_samples: int = 4000
    marker_size: int = 2
    marker_opacity: float = 0.6
    width: int = 1100
    height: int = 900

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "GlobalPcaRegressionVizConfig":
        raw = _to_dict(d) or {}
        valid_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class VisualizationConfig:
    every: int = 500
    pca_every: int = 10000
    visualization_schedule: list | None = None
    cev: CEVVizConfig = field(default_factory=CEVVizConfig)
    belief_regression: BeliefRegressionVizConfig = field(default_factory=BeliefRegressionVizConfig)
    belief_simplex: BeliefSimplexVizConfig = field(default_factory=BeliefSimplexVizConfig)
    projected_simplex: ProjectedSimplexVizConfig = field(default_factory=ProjectedSimplexVizConfig)
    orthogonality: OrthogonalityVizConfig = field(default_factory=OrthogonalityVizConfig)
    global_pca_regression: GlobalPcaRegressionVizConfig = field(default_factory=GlobalPcaRegressionVizConfig)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | DictConfig | None) -> "VisualizationConfig":
        raw = _to_dict(d) or {}
        schedule = raw.get("visualization_schedule")
        if isinstance(schedule, list):
            schedule = [list(entry) for entry in schedule]
        else:
            schedule = None
        return cls(
            every=int(raw.get("every", 500)),
            pca_every=int(raw.get("pca_every", 10000)),
            visualization_schedule=schedule,
            cev=CEVVizConfig.from_dict(raw.get("cev")),
            belief_regression=BeliefRegressionVizConfig.from_dict(raw.get("belief_regression")),
            belief_simplex=BeliefSimplexVizConfig.from_dict(raw.get("belief_simplex")),
            projected_simplex=ProjectedSimplexVizConfig.from_dict(raw.get("projected_simplex")),
            orthogonality=OrthogonalityVizConfig.from_dict(raw.get("orthogonality")),
            global_pca_regression=GlobalPcaRegressionVizConfig.from_dict(raw.get("global_pca_regression")),
        )
