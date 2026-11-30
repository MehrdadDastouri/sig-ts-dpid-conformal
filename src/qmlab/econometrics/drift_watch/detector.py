"""Zero-allocation streaming concept drift detector powered by 1-Wasserstein metrics."""

from typing import Optional
import numpy as np
from numpy.typing import NDArray
from qmlab.econometrics.drift_watch.models import DriftMetricResult, DriftMonitorConfig
from qmlab.econometrics.drift_watch.wasserstein import WassersteinKernel


class StreamingDriftDetector:
    """
    Online drift monitoring engine comparing reference vs test windows in sub-millisecond time.
    """

    __slots__ = (
        "config",
        "step",
        "_quantile_grid",
        "_ref_buffer",
        "_test_buffer",
        "_ref_head",
        "_test_head",
        "_ref_filled",
        "_test_filled",
        "_calibrated_threshold",
        "_kernel",
    )

    def __init__(self, config: DriftMonitorConfig) -> None:
        self.config = config
        self.step: int = 0

        k = config.num_quantile_bins
        self._quantile_grid: NDArray[np.float64] = (np.arange(k, dtype=np.float64) + 0.5) / k

        self._ref_buffer: NDArray[np.float64] = np.zeros(config.reference_window_size, dtype=np.float64)
        self._test_buffer: NDArray[np.float64] = np.zeros(config.test_window_size, dtype=np.float64)

        self._ref_head: int = 0
        self._test_head: int = 0
        self._ref_filled: int = 0
        self._test_filled: int = 0

        self._calibrated_threshold: float = 0.0
        self._kernel = WassersteinKernel()

    def set_reference_data(self, reference_samples: NDArray[np.float64]) -> None:
        """Explicitly prime baseline reference window with historical calm training data."""
        n = len(reference_samples)
        limit = min(n, self.config.reference_window_size)
        self._ref_buffer[:limit] = reference_samples[-limit:]
        self._ref_filled = limit
        self._ref_head = 0
        self._calibrate_internal_threshold()

    def update(self, feature_val: float) -> Optional[DriftMetricResult]:
        """
        Ingest single incoming feature tick.
        Updates sliding test window and outputs drift diagnosis.
        """
        self.step += 1

        if self._ref_filled < self.config.reference_window_size:
            self._ref_buffer[self._ref_head] = feature_val
            self._ref_head = (self._ref_head + 1) % self.config.reference_window_size
            self._ref_filled += 1
            if self._ref_filled == self.config.reference_window_size:
                self._calibrate_internal_threshold()
            return None

        self._test_buffer[self._test_head] = feature_val
        self._test_head = (self._test_head + 1) % self.config.test_window_size
        if self._test_filled < self.config.test_window_size:
            self._test_filled += 1
        if self._test_filled < self.config.test_window_size:
            return None

        w1_dist = self._kernel.distance_quantile_grid(
            u_samples=self._ref_buffer,
            v_samples=self._test_buffer,
            quantile_grid=self._quantile_grid,
        )

        is_drift = w1_dist > self._calibrated_threshold

        ref_mean = float(np.mean(self._ref_buffer))
        test_mean = float(np.mean(self._test_buffer))
        ref_std = float(np.std(self._ref_buffer, ddof=1))
        test_std = float(np.std(self._test_buffer, ddof=1))

        return DriftMetricResult(
            step=self.step,
            wasserstein_distance=w1_dist,
            threshold=self._calibrated_threshold,
            is_drift_detected=is_drift,
            reference_mean=ref_mean,
            test_mean=test_mean,
            reference_std=ref_std,
            test_std=test_std,
        )

    def _calibrate_internal_threshold(self) -> None:
        """
        Self-bootstrap baseline variance to determine statistical significance threshold.
        """
        n = self._ref_filled
        half = n // 2
        first_half = self._ref_buffer[:half]
        second_half = self._ref_buffer[half : 2 * half]

        base_dist = self._kernel.distance_quantile_grid(
            u_samples=first_half,
            v_samples=second_half,
            quantile_grid=self._quantile_grid,
        )

        ref_std = float(np.std(self._ref_buffer, ddof=1))
        scale = max(1e-4, ref_std)
        self._calibrated_threshold = max(
            0.01, float(base_dist + (self.config.alert_threshold_multiplier * 0.15 * scale))
        )
