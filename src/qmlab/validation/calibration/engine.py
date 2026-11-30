from __future__ import annotations
from typing import Dict
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

def brier_score(y_true, y_prob) -> float:
    y = np.asarray(y_true, float)
    p = np.clip(np.asarray(y_prob, float), 1e-12, 1.0 - 1e-12)
    return float(np.mean((p - y) ** 2))

def brier_skill_score(y_true, y_prob) -> float:
    y = np.asarray(y_true, float)
    p_bar = float(np.mean(y))
    ref = p_bar * (1.0 - p_bar)
    return 0.0 if ref <= 1e-12 else float(1.0 - brier_score(y, y_prob) / ref)

def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> Dict[str, object]:
    y, p = np.asarray(y_true, float), np.clip(np.asarray(y_prob, float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = mce = 0.0
    b_acc, b_conf, b_cnt = [], [], []
    n = len(y)
    for b in range(n_bins):
        mask = (p >= edges[b]) & (p <= edges[b + 1] if b == n_bins - 1 else p < edges[b + 1])
        cnt = int(np.sum(mask))
        b_cnt.append(cnt)
        if cnt > 0:
            acc, conf = float(np.mean(y[mask])), float(np.mean(p[mask]))
            gap = abs(acc - conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
            b_acc.append(acc); b_conf.append(conf)
        else:
            b_acc.append(np.nan); b_conf.append(np.nan)
    return {"ece": float(ece), "mce": float(mce), "bin_acc": np.array(b_acc), "bin_conf": np.array(b_conf), "bin_count": np.array(b_cnt)}

class PlattCalibrator:
    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1e4, solver="lbfgs")
    @staticmethod
    def _logit(p):
        pc = np.clip(np.asarray(p, float), 1e-6, 1.0 - 1e-6)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)
    def fit(self, p_val, y_val) -> "PlattCalibrator":
        self._lr.fit(self._logit(p_val), np.asarray(y_val, np.int64))
        return self
    def predict(self, p_test) -> np.ndarray:
        return self._lr.predict_proba(self._logit(p_test))[:, 1]

class IsotonicCalibrator:
    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    def fit(self, p_val, y_val) -> "IsotonicCalibrator":
        self._iso.fit(np.asarray(p_val, float), np.asarray(y_val, float))
        return self
    def predict(self, p_test) -> np.ndarray:
        return np.asarray(self._iso.predict(np.asarray(p_test, float)), float)


class OnlineLogitCalibrator:
    """Strictly causal regime-modulated online logit-intercept recalibrator for prior shift."""

    def __init__(self, lr_base: float = 0.015, lr_stress: float = 0.060, b_clip: float = 2.5):
        self.lr_base = float(lr_base)
        self.lr_stress = float(lr_stress)
        self.b_clip = float(b_clip)

    def run_online(self, p_raw: np.ndarray, y_true: np.ndarray, stress: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, float)
        s = np.clip(np.asarray(stress, float), 0.0, 1.0)
        logits = np.log(p / (1.0 - p))
        out = np.empty_like(p)
        b = 0.0
        for t in range(len(p)):
            pt = 1.0 / (1.0 + np.exp(-(logits[t] + b)))
            out[t] = pt
            lr_t = self.lr_base + self.lr_stress * float(s[t])
            b = float(np.clip(b + lr_t * (y[t] - pt), -self.b_clip, self.b_clip))
        return out
