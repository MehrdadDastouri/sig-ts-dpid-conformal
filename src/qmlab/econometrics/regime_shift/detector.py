"""Online Bayesian changepoint detection engine with recursive sufficient statistic updates."""

import math
from typing import Optional
import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln, logsumexp
from qmlab.econometrics.regime_shift.models import NIGPrior, RegimeState


class BOCPDDetector:
    """
    Bayesian Online Changepoint Detector (Adams & MacKay, 2007)
    specialized for high-frequency return distribution shifts.
    """

    def __init__(
        self,
        hazard_rate: float = 100.0,
        prior: Optional[NIGPrior] = None,
        max_run_length: int = 250,
        cp_threshold: float = 0.5,
    ) -> None:
        if hazard_rate <= 0:
            raise ValueError(f"hazard_rate must be positive, got {hazard_rate}")

        self.hazard_rate = hazard_rate
        self.hazard_prob = 1.0 / hazard_rate
        self.log_hazard = math.log(self.hazard_prob)
        self.log_1_minus_hazard = math.log(1.0 - self.hazard_prob)

        self.prior = prior if prior is not None else NIGPrior(mu=0.0, kappa=1.0, alpha=1.0, beta=1.0)
        self.max_run_length = max_run_length
        self.cp_threshold = cp_threshold

        self.step: int = 0

        self._mu: NDArray[np.float64] = np.array([self.prior.mu], dtype=np.float64)
        self._kappa: NDArray[np.float64] = np.array([self.prior.kappa], dtype=np.float64)
        self._alpha: NDArray[np.float64] = np.array([self.prior.alpha], dtype=np.float64)
        self._beta: NDArray[np.float64] = np.array([self.prior.beta], dtype=np.float64)

        self._log_r: NDArray[np.float64] = np.array([0.0], dtype=np.float64)

    def _student_t_log_pdf(
        self, x: float, df: NDArray[np.float64], loc: NDArray[np.float64], scale_sq: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Vectorized Student-t log-density evaluation for predictive probabilities."""
        scale = np.sqrt(scale_sq)
        norm_diff = (x - loc) / scale

        log_c = gammaln((df + 1.0) * 0.5) - gammaln(df * 0.5) - 0.5 * np.log(df * math.pi) - np.log(scale)
        log_kernel = -0.5 * (df + 1.0) * np.log1p((norm_diff ** 2) / df)
        return log_c + log_kernel

    def update(self, x: float) -> RegimeState:
        """
        Ingest new observation x_t and update run length posterior distribution.
        Time complexity: O(K) where K <= max_run_length.
        """
        self.step += 1

        # 1. Evaluate predictive distribution: P(x_t | r_{t-1}, x^{(r)})
        df = 2.0 * self._alpha
        scale_sq = (self._beta * (self._kappa + 1.0)) / (self._alpha * self._kappa)
        log_pred = self._student_t_log_pdf(x, df=df, loc=self._mu, scale_sq=scale_sq)

        # 2. Evaluate joint probability growth and changepoint probabilities
        log_growth = self._log_r + log_pred + self.log_1_minus_hazard
        log_cp = logsumexp(self._log_r + log_pred + self.log_hazard)

        new_log_r = np.empty(len(log_growth) + 1, dtype=np.float64)
        new_log_r[0] = log_cp
        new_log_r[1:] = log_growth

        # 3. Update sufficient statistics for all run lengths
        new_kappa = np.empty(len(self._kappa) + 1, dtype=np.float64)
        new_kappa[0] = self.prior.kappa
        new_kappa[1:] = self._kappa + 1.0

        new_alpha = np.empty(len(self._alpha) + 1, dtype=np.float64)
        new_alpha[0] = self.prior.alpha
        new_alpha[1:] = self._alpha + 0.5

        new_mu = np.empty(len(self._mu) + 1, dtype=np.float64)
        new_mu[0] = self.prior.mu
        new_mu[1:] = (self._kappa * self._mu + x) / new_kappa[1:]

        new_beta = np.empty(len(self._beta) + 1, dtype=np.float64)
        new_beta[0] = self.prior.beta
        new_beta[1:] = self._beta + 0.5 * (self._kappa * ((x - self._mu) ** 2)) / new_kappa[1:]

        # 4. Pruning: Keep only top K hypotheses or truncate at max_run_length
        if len(new_log_r) > self.max_run_length:
            new_log_r = new_log_r[: self.max_run_length]
            new_kappa = new_kappa[: self.max_run_length]
            new_alpha = new_alpha[: self.max_run_length]
            new_mu = new_mu[: self.max_run_length]
            new_beta = new_beta[: self.max_run_length]

        # 5. Normalize log joint to get run length posterior: P(r_t | x_{1:t})
        log_evidence = logsumexp(new_log_r)
        post_log_r = new_log_r - log_evidence
        post_r = np.exp(post_log_r)

        self._log_r = post_log_r
        self._kappa = new_kappa
        self._alpha = new_alpha
        self._mu = new_mu
        self._beta = new_beta

        cp_prob = float(post_r[1]) if (self.step > 1 and len(post_r) > 1) else 0.0
        map_run_length = int(np.argmax(post_r))

        expected_mean = float(np.sum(post_r * self._mu))
        expected_var = float(np.sum(post_r * (self._beta / (self._alpha - 0.5))))

        is_cp = cp_prob >= self.cp_threshold

        return RegimeState(
            step=self.step,
            changepoint_probability=cp_prob,
            max_aposteriori_run_length=map_run_length,
            run_length_probabilities=post_r,
            expected_mean=expected_mean,
            expected_variance=expected_var,
            is_changepoint=is_cp,
        )

    def reset(self) -> None:
        """Reset state to prior."""
        self.step = 0
        self._mu = np.array([self.prior.mu], dtype=np.float64)
        self._kappa = np.array([self.prior.kappa], dtype=np.float64)
        self._alpha = np.array([self.prior.alpha], dtype=np.float64)
        self._beta = np.array([self.prior.beta], dtype=np.float64)
        self._log_r = np.array([0.0], dtype=np.float64)
