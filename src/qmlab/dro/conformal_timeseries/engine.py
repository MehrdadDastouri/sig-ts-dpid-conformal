from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    q = float(np.clip(q, 0.0, 1.0))
    if q <= 0.0:
        return float(np.min(values))
    if q >= 1.0:
        return float(np.max(values))
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    tot = float(np.sum(w))
    if tot <= 0.0:
        return float(np.quantile(v, q))
    idx = min(int(np.searchsorted(np.cumsum(w) / tot, q, side="left")), len(v) - 1)
    return float(v[idx])

def cqr_score(y: float, q_lo: float, q_hi: float) -> float:
    return float(max(q_lo - y, y - q_hi))

class SplitCQR:
    def __init__(self, alpha: float = 0.10):
        self.alpha, self.q_hat = float(alpha), 0.0
    def fit(self, y_cal: np.ndarray, lo_cal: np.ndarray, hi_cal: np.ndarray) -> "SplitCQR":
        scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        n = len(scores)
        lvl = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(n, 1))
        self.q_hat = float(np.quantile(scores, lvl, method="higher"))
        return self
    def predict(self, lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return lo - self.q_hat, hi + self.q_hat

class RollingCQR:
    def __init__(self, alpha: float = 0.10, window: int = 576):
        self.alpha, self.window = float(alpha), int(window)
    def run_online(self, y_cal, lo_cal, hi_cal, y_test, lo_test, hi_test):
        buf = deque(np.maximum(lo_cal - y_cal, y_cal - hi_cal)[-self.window:].tolist(), maxlen=self.window)
        n = len(y_test)
        out_lo, out_hi = np.empty(n), np.empty(n)
        for t in range(n):
            arr = np.fromiter(buf, dtype=np.float64, count=len(buf))
            m = len(arr)
            lvl = min(1.0, np.ceil((m + 1) * (1.0 - self.alpha)) / max(m, 1))
            q_t = float(np.quantile(arr, lvl, method="higher")) if m > 0 else 0.0
            out_lo[t], out_hi[t] = lo_test[t] - q_t, hi_test[t] + q_t
            buf.append(cqr_score(y_test[t], lo_test[t], hi_test[t]))
        return out_lo, out_hi

class ACIConformal:
    def __init__(self, alpha: float = 0.10, gamma: float = 0.01, window: int = 576, alpha_bounds=(0.002, 0.50)):
        self.alpha, self.gamma, self.window = float(alpha), float(gamma), int(window)
        self.alpha_min, self.alpha_max = float(alpha_bounds[0]), float(alpha_bounds[1])
    def run_online(self, y_cal, lo_cal, hi_cal, y_test, lo_test, hi_test):
        buf = deque(np.maximum(lo_cal - y_cal, y_cal - hi_cal)[-self.window:].tolist(), maxlen=self.window)
        alpha_t, n = self.alpha, len(y_test)
        out_lo, out_hi, a_hist = np.empty(n), np.empty(n), np.empty(n)
        for t in range(n):
            a_hist[t] = alpha_t
            arr = np.fromiter(buf, dtype=np.float64, count=len(buf))
            q_t = float(np.quantile(arr, float(np.clip(1.0 - alpha_t, 0.0, 1.0)), method="higher")) if len(arr) > 0 else 0.0
            lo_t, hi_t = lo_test[t] - q_t, hi_test[t] + q_t
            out_lo[t], out_hi[t] = lo_t, hi_t
            err_t = 1.0 if (y_test[t] < lo_t or y_test[t] > hi_t) else 0.0
            alpha_t = float(np.clip(alpha_t + self.gamma * (self.alpha - err_t), self.alpha_min, self.alpha_max))
            buf.append(cqr_score(y_test[t], lo_test[t], hi_test[t]))
        return out_lo, out_hi, a_hist

class NexCPConformal:
    def __init__(self, alpha: float = 0.10, rho: float = 0.99, window: int = 576):
        self.alpha, self.rho, self.window = float(alpha), float(rho), int(window)
    def run_online(self, y_cal, lo_cal, hi_cal, y_test, lo_test, hi_test):
        buf = deque(np.maximum(lo_cal - y_cal, y_cal - hi_cal)[-self.window:].tolist(), maxlen=self.window)
        n = len(y_test)
        out_lo, out_hi = np.empty(n), np.empty(n)
        for t in range(n):
            arr = np.fromiter(buf, dtype=np.float64, count=len(buf))
            w = self.rho ** np.arange(len(arr) - 1, -1, -1, dtype=np.float64)
            q_t = weighted_quantile(arr, w, 1.0 - self.alpha)
            out_lo[t], out_hi[t] = lo_test[t] - q_t, hi_test[t] + q_t
            buf.append(cqr_score(y_test[t], lo_test[t], hi_test[t]))
        return out_lo, out_hi

@dataclass
class RACIConfig:
    alpha: float = 0.10
    window: int = 576
    gamma_min: float = 0.008
    gamma_max: float = 0.060
    rho_calm: float = 0.995
    rho_min: float = 0.850
    beta_cp: float = 0.35
    beta_w1: float = 0.08
    gamma_ema: float = 0.15
    alpha_min: float = 0.001
    alpha_max: float = 0.500

class RACIConformal:
    def __init__(self, config: Optional[RACIConfig] = None):
        self.cfg = config or RACIConfig()
    def run_online(self, y_cal, lo_cal, hi_cal, y_test, lo_test, hi_test, cp_prob_test, w1_shift_test):
        cfg = self.cfg
        s_buf = deque(np.maximum(lo_cal - y_cal, y_cal - hi_cal)[-cfg.window:].tolist(), maxlen=cfg.window)
        w_buf = deque((cfg.rho_calm ** np.arange(len(s_buf) - 1, -1, -1, dtype=np.float64)).tolist(), maxlen=cfg.window)
        alpha_t, gamma_t, n = cfg.alpha, cfg.gamma_min, len(y_test)
        out_lo, out_hi = np.empty(n), np.empty(n)
        a_h, g_h, r_h = np.empty(n), np.empty(n), np.empty(n)
        for t in range(n):
            p_cp = float(np.clip(cp_prob_test[t], 0.0, 1.0))
            w1 = float(max(w1_shift_test[t], 0.0))
            ex = cfg.beta_cp * p_cp + cfg.beta_w1 * w1
            stress = 1.0 - np.exp(-ex)
            rho_t = float(np.clip(cfg.rho_calm * np.exp(-ex), cfg.rho_min, cfg.rho_calm))
            gamma_t = float((1.0 - cfg.gamma_ema) * gamma_t + cfg.gamma_ema * (cfg.gamma_min + (cfg.gamma_max - cfg.gamma_min) * stress))
            if len(w_buf) > 0:
                w_arr = np.fromiter(w_buf, dtype=np.float64, count=len(w_buf)) * rho_t
                s_arr = np.fromiter(s_buf, dtype=np.float64, count=len(s_buf))
                w_max = float(np.max(w_arr))
                if w_max > 0.0:
                    w_arr /= w_max
                q_t = weighted_quantile(s_arr, w_arr, 1.0 - alpha_t)
                w_buf = deque(w_arr.tolist(), maxlen=cfg.window)
            else:
                q_t = 0.0
            lo_t, hi_t = lo_test[t] - q_t, hi_test[t] + q_t
            out_lo[t], out_hi[t] = lo_t, hi_t
            a_h[t], g_h[t], r_h[t] = alpha_t, gamma_t, rho_t
            err_t = 1.0 if (y_test[t] < lo_t or y_test[t] > hi_t) else 0.0
            alpha_t = float(np.clip(alpha_t + gamma_t * (cfg.alpha - err_t), cfg.alpha_min, cfg.alpha_max))
            s_buf.append(cqr_score(y_test[t], lo_test[t], hi_test[t]))
            w_buf.append(1.0)
        return out_lo, out_hi, {"alpha_t": a_h, "gamma_t": g_h, "rho_t": r_h}

def interval_metrics(y, lo, hi, alpha: float = 0.10, roll_window: int = 288) -> Dict[str, float]:
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    cov = ((y >= lo) & (y <= hi)).astype(float)
    miss = 1.0 - cov
    max_streak = cur = 0
    for m in miss:
        cur = cur + 1 if m > 0.5 else 0
        if cur > max_streak:
            max_streak = cur
    if len(cov) >= roll_window:
        cs = np.cumsum(np.insert(cov, 0, 0.0))
        rc = (cs[roll_window:] - cs[:-roll_window]) / float(roll_window)
        worst_loc, loc_std = float(np.min(rc)), float(np.std(rc))
    else:
        worst_loc, loc_std = float(np.mean(cov)), 0.0
    width = hi - lo
    winkler = width + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    ql, qh = alpha / 2.0, 1.0 - alpha / 2.0
    pin = 0.5 * (np.mean(np.maximum(ql * (y - lo), (ql - 1.0) * (y - lo))) + np.mean(np.maximum(qh * (y - hi), (qh - 1.0) * (y - hi))))
    return {
        "marginal_coverage": float(np.mean(cov)),
        "coverage_gap": float(abs(np.mean(cov) - (1.0 - alpha))),
        "worst_local_coverage": worst_loc,
        "local_coverage_std": loc_std,
        "max_miscoverage_streak": float(max_streak),
        "mean_width": float(np.mean(width)),
        "winkler_score": float(np.mean(winkler)),
        "pinball_loss": float(pin),
    }


@dataclass
class TSDPIDConfig:
    alpha: float = 0.10
    delay: int = 12
    eta_calm: float = 0.15
    eta_burst: float = 0.90
    lam_decay: float = 0.97
    v_clip: Tuple[float, float] = (-0.5, 2.5)
    early_breach: bool = True
    early_stress_floor: float = 0.25


class TwoTimeScaleDPID:
    """Two-Time-Scale Delay-Compensated Score-Space Conformal PID (Sig-TS-DPID).

    Decouples score tracking into:
      - Constant-gain slow integrator u_t (zero ratchet bias, O(H / (eta_calm * T)) coverage bound).
      - Exponentially decaying regime-gated fast burst channel v_t driven by BOCPD + W1 stress
        and optional exact causal early upper-breach detection for monotone realized variance.
    """

    def __init__(self, config: Optional[TSDPIDConfig] = None):
        self.cfg = config or TSDPIDConfig()

    def run_asymmetric_interval(
        self,
        y: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        q0_lo: float,
        q0_hi: float,
        stress: np.ndarray,
        rv_step: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        cfg = self.cfg
        n = len(y)
        a_side = cfg.alpha / 2.0
        s_slow = cfg.eta_calm / float(cfg.delay)
        s_fast = cfg.eta_burst / float(cfg.delay)

        u_lo = u_hi = v_hi = 0.0
        out_lo, out_hi = np.empty(n, float), np.empty(n, float)
        err_lo, err_hi = np.zeros(n, float), np.zeros(n, float)
        u_hi_h, v_hi_h = np.empty(n, float), np.empty(n, float)
        eb_trig = np.zeros(n, float)
        early_done = np.zeros(n, dtype=bool)
        cs_rv = np.cumsum(np.insert(np.asarray(rv_step, float), 0, 0.0)) if rv_step is not None else None

        for t in range(n):
            st_t = float(np.clip(stress[t], 0.0, 1.0))
            v_hi *= cfg.lam_decay

            if t >= cfg.delay:
                k = t - cfg.delay
                u_lo += s_slow * (err_lo[k] - a_side)
                if not early_done[k]:
                    u_hi += s_slow * (err_hi[k] - a_side)
                    v_hi += s_fast * st_t * (err_hi[k] - a_side)
                else:
                    u_hi -= s_slow * a_side
                    v_hi -= s_fast * st_t * a_side

            if cfg.early_breach and cs_rv is not None and cfg.delay > 1 and t >= 2:
                for k in range(max(0, t - cfg.delay + 1), t):
                    if not early_done[k]:
                        if (cs_rv[t + 1] - cs_rv[k + 1]) / float(cfg.delay) > np.exp(out_hi[k]):
                            early_done[k] = True
                            eb_trig[t] += 1.0
                            u_hi += s_slow
                            v_hi += s_fast * max(st_t, cfg.early_stress_floor)

            v_hi = float(np.clip(v_hi, cfg.v_clip[0], cfg.v_clip[1]))
            out_lo[t] = lo[t] - (q0_lo + u_lo)
            out_hi[t] = hi[t] + (q0_hi + u_hi + v_hi)
            u_hi_h[t], v_hi_h[t] = u_hi, v_hi
            err_lo[t] = 1.0 if y[t] < out_lo[t] else 0.0
            err_hi[t] = 1.0 if y[t] > out_hi[t] else 0.0

        return out_lo, out_hi, {"u_hi": u_hi_h, "v_hi": v_hi_h, "early_breaches": eb_trig}

    def run_onesided_quantile(
        self,
        z: np.ndarray,
        q0: float,
        stress: np.ndarray,
        q_floor: float = 0.5,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        cfg = self.cfg
        n = len(z)
        s_slow = cfg.eta_calm / float(cfg.delay)
        s_fast = cfg.eta_burst / float(cfg.delay)
        u = v = 0.0
        q_out, u_h, v_h = np.empty(n, float), np.empty(n, float), np.empty(n, float)
        errs = np.zeros(n, float)
        for t in range(n):
            v *= cfg.lam_decay
            if t >= cfg.delay:
                diff = errs[t - cfg.delay] - cfg.alpha
                u += s_slow * diff
                v += s_fast * float(np.clip(stress[t], 0.0, 1.0)) * diff
            v = float(np.clip(v, cfg.v_clip[0], cfg.v_clip[1]))
            q_t = max(q_floor, q0 + u + v)
            q_out[t], u_h[t], v_h[t] = q_t, u, v
            errs[t] = 1.0 if z[t] > q_t else 0.0
        return q_out, {"u": u_h, "v": v_h}
