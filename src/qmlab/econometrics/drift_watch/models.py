"""Domain models for Wasserstein distance tracking, drift alerts, and buffer configurations."""

from dataclasses import dataclass


@dataclass(slots=True)
class DriftMetricResult:
    """Calculated Wasserstein-1 drift metrics for a streaming update."""
    step: int
    wasserstein_distance: float
    threshold: float
    is_drift_detected: bool
    reference_mean: float
    test_mean: float
    reference_std: float
    test_std: float


@dataclass(slots=True)
class DriftMonitorConfig:
    """Configuration parameters for streaming distribution drift monitoring."""
    reference_window_size: int
    test_window_size: int
    num_quantile_bins: int = 100
    alert_threshold_multiplier: float = 3.0
    warmup_steps: int = 500
