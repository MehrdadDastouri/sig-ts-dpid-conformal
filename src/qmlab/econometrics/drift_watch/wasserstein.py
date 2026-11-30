"""High-speed 1D Wasserstein-1 (Earth Mover's Distance) computation engine."""

import numpy as np
from numpy.typing import NDArray


class WassersteinKernel:
    """Computes exact and quantile-accelerated 1D Wasserstein-1 distances."""

    @staticmethod
    def distance_equal_length_sorted(
        u_sorted: NDArray[np.float64],
        v_sorted: NDArray[np.float64],
    ) -> float:
        """
        Closed-form 1-Wasserstein distance for equal-sized sorted arrays in O(N).
        W_1 = mean(|u_{(i)} - v_{(i)}|)
        """
        return float(np.mean(np.abs(u_sorted - v_sorted)))

    @classmethod
    def distance_quantile_grid(
        cls,
        u_samples: NDArray[np.float64],
        v_samples: NDArray[np.float64],
        quantile_grid: NDArray[np.float64],
    ) -> float:
        """
        Evaluate W_1 across an arbitrary sample size via quantile discretization in O(N log N + K).
        """
        q_u = np.quantile(u_samples, quantile_grid, method="linear")
        q_v = np.quantile(v_samples, quantile_grid, method="linear")

        return float(np.mean(np.abs(q_u - q_v)))
