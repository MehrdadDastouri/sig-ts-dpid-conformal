"""Domain models for Bayesian Online Changepoint Detection priors, states, and signals."""

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class NIGPrior:
    """Normal-Inverse-Gamma conjugate prior parameters for Gaussian observation models."""
    mu: float      # Prior mean estimate
    kappa: float   # Precision weight of prior mean
    alpha: float   # Shape parameter of variance distribution (half degrees of freedom)
    beta: float    # Scale parameter of variance distribution (sum of squared errors)


@dataclass(slots=True)
class RegimeState:
    """Belief state at a specific time step."""
    step: int
    changepoint_probability: float
    max_aposteriori_run_length: int
    run_length_probabilities: NDArray[np.float64]
    expected_mean: float
    expected_variance: float
    is_changepoint: bool
