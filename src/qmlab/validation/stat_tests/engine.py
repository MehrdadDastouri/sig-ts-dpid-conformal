from __future__ import annotations
from typing import Callable, Dict
import numpy as np
from scipy import stats

def diebold_mariano_test(loss_a, loss_b, h: int = 1, harvey_correction: bool = True) -> Dict[str, float]:
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    dm_mean = float(np.mean(d))
    dc = d - dm_mean
    lags = max(0, int(h) - 1) if h > 1 else int(np.floor(n ** (1.0 / 3.0)))
    lrv = float(np.dot(dc, dc) / n)
    for k in range(1, lags + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * float(np.dot(dc[k:], dc[:-k]) / n)
    dm = dm_mean / np.sqrt(max(lrv, 1e-18) / n)
    if harvey_correction:
        dm = float(dm * np.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n))
        pval = float(2.0 * stats.t.sf(abs(dm), df=n - 1))
    else:
        pval = float(2.0 * stats.norm.sf(abs(dm)))
    return {"dm_stat": float(dm), "p_value": pval, "mean_diff": dm_mean}

def kupiec_pof_test(violations, alpha: float = 0.05) -> Dict[str, float]:
    v = np.asarray(violations, np.int64)
    n, x = len(v), int(np.sum(v))
    p = np.clip(x / max(n, 1), 1e-12, 1.0 - 1e-12)
    a = np.clip(float(alpha), 1e-12, 1.0 - 1e-12)
    lr = max(0.0, float(-2.0 * (((n - x) * np.log(1 - a) + x * np.log(a)) - ((n - x) * np.log(1 - p) + x * np.log(p)))))
    return {"lr_uc": lr, "p_value": float(stats.chi2.sf(lr, df=1)), "violation_rate": float(x / max(n, 1)), "n_violations": float(x)}

def christoffersen_test(violations, alpha: float = 0.05) -> Dict[str, float]:
    v = np.asarray(violations, np.int64)
    uc = kupiec_pof_test(v, alpha)
    v0, v1 = v[:-1], v[1:]
    n00, n01 = int(np.sum((v0 == 0) & (v1 == 0))), int(np.sum((v0 == 0) & (v1 == 1)))
    n10, n11 = int(np.sum((v0 == 1) & (v1 == 0))), int(np.sum((v0 == 1) & (v1 == 1)))
    p0 = np.clip(n01 / max(n00 + n01, 1), 1e-12, 1.0 - 1e-12)
    p1 = np.clip(n11 / max(n10 + n11, 1), 1e-12, 1.0 - 1e-12)
    pi = np.clip((n01 + n11) / max(n00 + n01 + n10 + n11, 1), 1e-12, 1.0 - 1e-12)
    ll0 = (n00 + n10) * np.log(1 - pi) + (n01 + n11) * np.log(pi)
    ll1 = n00 * np.log(1 - p0) + n01 * np.log(p0) + n10 * np.log(1 - p1) + n11 * np.log(p1)
    lr_ind = max(0.0, float(-2.0 * (ll0 - ll1)))
    lr_cc = float(uc["lr_uc"] + lr_ind)
    return {"lr_uc": uc["lr_uc"], "p_uc": uc["p_value"], "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, df=1)), "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, df=2)), "violation_rate": uc["violation_rate"]}

def check_causal_leakage(feature_fn: Callable[[np.ndarray], np.ndarray], raw_series, shock_idx: int, tol: float = 1e-12):
    base = np.asarray(raw_series, float)
    pert = base.copy()
    pert[shock_idx + 1 :] = pert[shock_idx + 1 :] * 3.7 + 123.45
    diff = np.nan_to_num(np.abs(np.asarray(feature_fn(base), float)[: shock_idx + 1] - np.asarray(feature_fn(pert), float)[: shock_idx + 1]), nan=0.0)
    mx = float(np.max(diff))
    return {"passed": bool(mx <= tol), "max_prefix_diff": mx}
