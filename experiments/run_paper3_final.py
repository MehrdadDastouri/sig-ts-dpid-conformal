from __future__ import annotations
import json, subprocess, time, warnings
from collections import deque
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qmlab.dro.conformal_timeseries import (
    ACIConformal, RACIConfig, RACIConformal, SplitCQR, TSDPIDConfig, TwoTimeScaleDPID,
    interval_metrics, weighted_quantile,
)
from qmlab.validation.calibration import (
    IsotonicCalibrator, OnlineLogitCalibrator, PlattCalibrator,
    brier_score, brier_skill_score, expected_calibration_error,
)
from qmlab.validation.cpcv_validator import CombinatorialPurgedCV
from qmlab.validation.stat_tests import christoffersen_test, diebold_mariano_test

warnings.filterwarnings("ignore")
RES_DIR = Path("papers/paper03_sig_raci/results")

HAR_COLS = ["log_rv_1", "log_rv_3", "log_rv_12", "log_rv_72", "log_rv_288"]
MICRO_COLS = HAR_COLS + ["jump_ratio", "bar_ret", "abs_ret", "neg_ret", "log_qvol", "tick_imb", "sin_hour", "cos_hour"]
H = 12


def fit_lgb_reg(Xtr, ytr, Xv, yv, obj="regression", alpha=None):
    kw = dict(objective=obj, n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=60,
              subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1)
    if alpha is not None:
        kw["alpha"] = alpha
    m = lgb.LGBMRegressor(**kw)
    m.fit(Xtr, ytr, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def fit_lgb_cls(Xtr, ytr, Xv=None, yv=None):
    m = lgb.LGBMClassifier(
        objective="binary", n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=60,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    if Xv is not None:
        m.fit(Xtr, ytr, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    else:
        m.fit(Xtr, ytr)
    return m


def run_delayed_asym_window(y, lo, hi, delay=12, window=576, rho=1.0, alpha=0.10):
    n, a_side = len(y), alpha / 2.0
    bl, bh = deque(maxlen=window), deque(maxlen=window)
    ol, oh = np.empty(n), np.empty(n)
    for t in range(n):
        if t >= delay:
            k = t - delay
            bl.append(float(lo[k] - y[k]))
            bh.append(float(y[k] - hi[k]))
        if len(bh) < 30:
            ql = qh = 0.0
        else:
            al, ah = np.fromiter(bl, float, count=len(bl)), np.fromiter(bh, float, count=len(bh))
            if rho >= 1.0:
                lvl = min(1.0, np.ceil((len(al) + 1) * (1.0 - a_side)) / len(al))
                ql, qh = float(np.quantile(al, lvl, method="higher")), float(np.quantile(ah, lvl, method="higher"))
            else:
                w = rho ** np.arange(len(al) - 1, -1, -1, dtype=float)
                ql, qh = weighted_quantile(al, w, 1.0 - a_side), weighted_quantile(ah, w, 1.0 - a_side)
        ol[t], oh[t] = lo[t] - ql, hi[t] + qh
    return ol, oh


def run_naive_delayed_aci(y, lo, hi, delay=12, window=576, gamma=0.01, alpha=0.10):
    n, a_side = len(y), alpha / 2.0
    bl, bh = deque(maxlen=window), deque(maxlen=window)
    al_t = ah_t = a_side
    ol, oh = np.empty(n), np.empty(n)
    el, eh = np.zeros(n), np.zeros(n)
    for t in range(n):
        if t >= delay:
            k = t - delay
            bl.append(float(lo[k] - y[k]))
            bh.append(float(y[k] - hi[k]))
            al_t = float(np.clip(al_t + gamma * (a_side - el[k]), 0.002, 0.30))
            ah_t = float(np.clip(ah_t + gamma * (a_side - eh[k]), 0.002, 0.30))
        if len(bh) < 30:
            ql = qh = 0.0
        else:
            al = np.fromiter(bl, float, count=len(bl))
            ah = np.fromiter(bh, float, count=len(bh))
            ql = float(np.quantile(al, float(np.clip(1.0 - al_t, 0.0, 1.0)), method="higher"))
            qh = float(np.quantile(ah, float(np.clip(1.0 - ah_t, 0.0, 1.0)), method="higher"))
        ol[t], oh[t] = lo[t] - ql, hi[t] + qh
        el[t] = 1.0 if y[t] < ol[t] else 0.0
        eh[t] = 1.0 if y[t] > oh[t] else 0.0
    return ol, oh


def run_ratchet_single_int(y, lo, hi, rv_5m, stress, q0_lo, q0_hi, eta_calm=0.15, eta_stress=0.75, delay=12, alpha=0.10):
    n, a_side = len(y), alpha / 2.0
    u_lo = u_hi = 0.0
    eta_t = eta_calm
    ol, oh = np.empty(n), np.empty(n)
    el, eh = np.zeros(n), np.zeros(n)
    ed = np.zeros(n, dtype=bool)
    cs_rv = np.cumsum(np.insert(rv_5m, 0, 0.0))
    for t in range(n):
        eta_t = 0.8 * eta_t + 0.2 * (eta_calm + (eta_stress - eta_calm) * float(stress[t]))
        sl, sh = eta_calm / float(delay), eta_t / float(delay)
        if t >= delay:
            k = t - delay
            u_lo += sl * (el[k] - a_side)
            u_hi += sh * (eh[k] - a_side) if not ed[k] else (-sh * a_side)
        if t >= 2:
            for k in range(max(0, t - delay + 1), t):
                if not ed[k] and (cs_rv[t + 1] - cs_rv[k + 1]) / float(delay) > np.exp(oh[k]):
                    ed[k] = True
                    u_hi += sh
        ol[t], oh[t] = lo[t] - (q0_lo + u_lo), hi[t] + (q0_hi + u_hi)
        el[t], eh[t] = (1.0 if y[t] < ol[t] else 0.0), (1.0 if y[t] > oh[t] else 0.0)
    return ol, oh


def run_delayed_rolling_var(z, delay=12, window=576, alpha=0.05):
    n, buf = len(z), deque(maxlen=window)
    out = np.empty(n)
    for t in range(n):
        if t >= delay:
            buf.append(float(z[t - delay]))
        if len(buf) < 30:
            out[t] = 1.64485
        else:
            a = np.fromiter(buf, float, count=len(buf))
            lvl = min(1.0, np.ceil((len(a) + 1) * (1.0 - alpha)) / len(a))
            out[t] = max(0.5, float(np.quantile(a, lvl, method="higher")))
    return out


def wink_vec(y, lo, hi, a=0.10):
    return (hi - lo) + (2.0 / a) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))


def main() -> None:
    t0 = time.perf_counter()
    df_raw = pd.read_parquet(RES_DIR / "dataset_5m.parquet")
    SIG_COLS = [c for c in df_raw.columns if c.startswith(("sig1_", "sig2_", "levy_", "sig3_"))]
    ALL_COLS = MICRO_COLS + SIG_COLS

    # Build 1h targets and keep raw & asinh-compressed signature copies
    rv_raw = np.exp(df_raw["log_rv_1"].to_numpy(float))
    r_raw = df_raw["bar_ret"].to_numpy(float)
    cs_rv = np.cumsum(np.insert(rv_raw, 0, 0.0))
    cs_r = np.cumsum(np.insert(r_raw, 0, 0.0))

    df_raw["y_lrv_1h"] = np.nan
    df_raw["y_ret_1h"] = np.nan
    df_raw.iloc[:-H, df_raw.columns.get_loc("y_lrv_1h")] = np.log(np.maximum((cs_rv[H + 1 :] - cs_rv[1:-H]) / H, 1e-12))
    df_raw.iloc[:-H, df_raw.columns.get_loc("y_ret_1h")] = cs_r[H + 1 :] - cs_r[1:-H]
    df_raw = df_raw.iloc[:-H].copy()

    df = df_raw.copy()
    for c in SIG_COLS:
        df[c] = np.arcsinh(df[c].to_numpy(float))

    m_tr = df["month"].isin(["2024-04", "2024-05", "2024-06"]).to_numpy()
    m_val = (df["month"] == "2024-07").to_numpy()
    m_oos = df["month"].isin(["2024-08", "2024-09"]).to_numpy()
    m_vo = m_val | m_oos

    df_vo = df.loc[m_vo]
    is_val = (df_vo["month"] == "2024-07").to_numpy()
    is_oos = df_vo["month"].isin(["2024-08", "2024-09"]).to_numpy()
    df_oos = df_vo.loc[is_oos]
    n_val = int(np.sum(is_val))

    idx_aug = (df_oos["month"] == "2024-08").to_numpy()
    idx_sep = (df_oos["month"] == "2024-09").to_numpy()
    idx_crash = np.asarray((df_oos.index >= "2024-08-01") & (df_oos.index < "2024-08-06"), dtype=bool)
    splits_oos = {"Aug_Full": idx_aug, "Aug_Crash_1_5": idx_crash, "Sep_Stat": idx_sep}

    # Strictly train-only 90th-percentile regime gates
    cp_gate = float(np.quantile(df.loc[m_tr, "cp_prob"].to_numpy(float), 0.90))
    w1_gate = float(np.quantile(df.loc[m_tr, "w1_shift"].to_numpy(float), 0.90))
    cp_ex = np.maximum(df_vo["cp_prob"].to_numpy(float) - cp_gate, 0.0)
    w1_ex = np.maximum(df_vo["w1_shift"].to_numpy(float) - w1_gate, 0.0)
    stress_vo = 1.0 - np.exp(-(2.5 * cp_ex + 1.2 * w1_ex))
    rv_vo = np.exp(df_vo["log_rv_1"].to_numpy(float))

    X_tr, X_val, X_vo = df.loc[m_tr, ALL_COLS].to_numpy(float), df.loc[m_val, ALL_COLS].to_numpy(float), df_vo[ALL_COLS].to_numpy(float)
    X_oos = X_vo[is_oos]

    # ==========================================================================
    # EXP 1: PATH SIGNATURES & ASINH STABILIZATION (h=1 5m & h=12 1h)
    # ==========================================================================
    exp1 = {}
    for h_lbl, tgt, h_dm in [("h1_5m", "y_log_rv_next", 1), ("h12_1h", "y_lrv_1h", 12)]:
        ytr, yv, yo = df.loc[m_tr, tgt].to_numpy(float), df.loc[m_val, tgt].to_numpy(float), df_oos[tgt].to_numpy(float)
        preds = {}
        specs = [
            ("HAR-RV (OLS)", df, HAR_COLS, "ols"),
            ("HAR-Micro (Ridge)", df, MICRO_COLS, "ridge"),
            ("Raw-Sig (Ridge)", df_raw, ALL_COLS, "ridge"),
            ("asinh-Sig (Ridge)", df, ALL_COLS, "ridge"),
            ("HAR-Micro (LGBM)", df, MICRO_COLS, "lgbm"),
            ("asinh-Sig (LGBM)", df, ALL_COLS, "lgbm"),
        ]
        res_h = {}
        for nm, src_df, cols, kind in specs:
            xtr_s = src_df.loc[m_tr, cols].to_numpy(float)
            xv_s = src_df.loc[m_val, cols].to_numpy(float)
            xo_s = src_df.loc[m_oos, cols].to_numpy(float)
            if kind == "ols":
                mdl = make_pipeline(StandardScaler(), Ridge(alpha=1e-4)).fit(xtr_s, ytr)
            elif kind == "ridge":
                mdl = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(xtr_s, ytr)
            else:
                mdl = fit_lgb_reg(xtr_s, ytr, xv_s, yv)
            p = mdl.predict(xo_s)
            preds[nm] = p
            res_h[nm] = {
                "rmse_oos": float(np.sqrt(np.mean((yo - p) ** 2))),
                "mae_oos": float(np.mean(np.abs(yo - p))),
                "rmse_crash": float(np.sqrt(np.mean((yo[idx_crash] - p[idx_crash]) ** 2))),
                "r2_oos": float(1.0 - np.sum((yo - p) ** 2) / np.sum((yo - np.mean(yo)) ** 2)),
            }
        res_h["dm_ridge_asinh_vs_micro"] = diebold_mariano_test((yo - preds["asinh-Sig (Ridge)"]) ** 2, (yo - preds["HAR-Micro (Ridge)"]) ** 2, h=h_dm)
        res_h["dm_lgbm_asinh_vs_micro"] = diebold_mariano_test((yo - preds["asinh-Sig (LGBM)"]) ** 2, (yo - preds["HAR-Micro (LGBM)"]) ** 2, h=h_dm)
        exp1[h_lbl] = res_h

    # ==========================================================================
    # EXP 2: 1-HOUR (h=12) LOG-RV 90% INTERVALS — Sig-TS-DPID + ABLATIONS
    # ==========================================================================
    y_tr_1h = df.loc[m_tr, "y_lrv_1h"].to_numpy(float)
    y_val_1h = df.loc[m_val, "y_lrv_1h"].to_numpy(float)
    y_vo_1h = df_vo["y_lrv_1h"].to_numpy(float)
    y_oos_1h = y_vo_1h[is_oos]

    q05_1h = fit_lgb_reg(X_tr, y_tr_1h, X_val, y_val_1h, "quantile", 0.05)
    q95_1h = fit_lgb_reg(X_tr, y_tr_1h, X_val, y_val_1h, "quantile", 0.95)
    lo_vo, hi_vo = q05_1h.predict(X_vo), q95_1h.predict(X_vo)

    ql_sp = float(np.quantile(lo_vo[:n_val] - y_vo_1h[:n_val], min(1.0, np.ceil((n_val + 1) * 0.95) / n_val), method="higher"))
    qh_sp = float(np.quantile(y_vo_1h[:n_val] - hi_vo[:n_val], min(1.0, np.ceil((n_val + 1) * 0.95) / n_val), method="higher"))

    ts_ours_lo, ts_ours_hi, ts_diag = TwoTimeScaleDPID(
        TSDPIDConfig(alpha=0.10, delay=H, eta_calm=0.15, eta_burst=0.90, lam_decay=0.97, early_breach=True)
    ).run_asymmetric_interval(y_vo_1h, lo_vo, hi_vo, ql_sp, qh_sp, stress_vo, rv_step=rv_vo)

    iv_1h = {
        "Raw Sig-LGBM QR": (lo_vo[is_oos], hi_vo[is_oos]),
        "Asym Split CQR": ((lo_vo - ql_sp)[is_oos], (hi_vo + qh_sp)[is_oos]),
        "Delayed Rolling": tuple(x[is_oos] for x in run_delayed_asym_window(y_vo_1h, lo_vo, hi_vo, H, 576, 1.0)),
        "Delayed NexCP": tuple(x[is_oos] for x in run_delayed_asym_window(y_vo_1h, lo_vo, hi_vo, H, 576, 0.994)),
        "Naive Delayed ACI": tuple(x[is_oos] for x in run_naive_delayed_aci(y_vo_1h, lo_vo, hi_vo, H, 576, 0.01)),
        "Fixed QT (0.15)": tuple(x[is_oos] for x in TwoTimeScaleDPID(TSDPIDConfig(0.10, H, 0.15, 0.0, 0.97, early_breach=False)).run_asymmetric_interval(y_vo_1h, lo_vo, hi_vo, ql_sp, qh_sp, stress_vo)[:2]),
        "Fixed QT (0.75)": tuple(x[is_oos] for x in TwoTimeScaleDPID(TSDPIDConfig(0.10, H, 0.75, 0.0, 0.97, early_breach=False)).run_asymmetric_interval(y_vo_1h, lo_vo, hi_vo, ql_sp, qh_sp, stress_vo)[:2]),
        "Single-Int (Ratchet)": tuple(x[is_oos] for x in run_ratchet_single_int(y_vo_1h, lo_vo, hi_vo, rv_vo, stress_vo, ql_sp, qh_sp)),
        "Abl: +EarlyBreach": tuple(x[is_oos] for x in TwoTimeScaleDPID(TSDPIDConfig(0.10, H, 0.15, 0.0, 0.97, early_breach=True)).run_asymmetric_interval(y_vo_1h, lo_vo, hi_vo, ql_sp, qh_sp, stress_vo, rv_step=rv_vo)[:2]),
        "Abl: +TS-Burst": tuple(x[is_oos] for x in TwoTimeScaleDPID(TSDPIDConfig(0.10, H, 0.15, 0.90, 0.97, early_breach=False)).run_asymmetric_interval(y_vo_1h, lo_vo, hi_vo, ql_sp, qh_sp, stress_vo)[:2]),
        "Sig-TS-DPID (Ours)": (ts_ours_lo[is_oos], ts_ours_hi[is_oos]),
    }

    exp2 = {}
    for sname, mask in splits_oos.items():
        rw = 144 if sname == "Aug_Crash_1_5" else 288
        exp2[sname] = {nm: interval_metrics(y_oos_1h[mask], lo[mask], hi[mask], 0.10, rw) for nm, (lo, hi) in iv_1h.items()}

    rlo, rhi = iv_1h["Sig-TS-DPID (Ours)"]
    exp2_dm = {}
    for b in ["Raw Sig-LGBM QR", "Asym Split CQR", "Delayed Rolling", "Delayed NexCP", "Naive Delayed ACI", "Fixed QT (0.15)", "Fixed QT (0.75)", "Single-Int (Ratchet)"]:
        blo, bhi = iv_1h[b]
        exp2_dm[b] = {
            sn: diebold_mariano_test(wink_vec(y_oos_1h[mk], rlo[mk], rhi[mk]), wink_vec(y_oos_1h[mk], blo[mk], bhi[mk]), h=12)
            for sn, mk in splits_oos.items()
        }

    # ==========================================================================
    # EXP 3: 15-PATH CPCV & ONLINE RM-PLATT RECALIBRATION UNDER PRIOR SHIFT
    # ==========================================================================
    m_dev = df["month"].isin(["2024-04", "2024-05", "2024-06", "2024-07"]).to_numpy()
    df_dev = df.loc[m_dev]
    y_dev_c = df_dev["y_tail_next"].to_numpy(int)
    cpcv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, purge_bars=12, embargo_bars=12)

    exp3_cpcv = {}
    for nm, cols, is_lr in [("Logistic (HAR)", HAR_COLS, True), ("LGBM (HAR-Micro)", MICRO_COLS, False), ("LGBM (asinh-Sig)", ALL_COLS, False)]:
        Xd = df_dev[cols].to_numpy(float)
        bs, bss, pr, roc = [], [], [], []
        for tri, tei in cpcv.split(len(df_dev)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(Xd[tri], y_dev_c[tri]) if is_lr else fit_lgb_cls(Xd[tri], y_dev_c[tri])
            p = clf.predict_proba(Xd[tei])[:, 1]
            bs.append(brier_score(y_dev_c[tei], p)); bss.append(brier_skill_score(y_dev_c[tei], p))
            pr.append(float(average_precision_score(y_dev_c[tei], p))); roc.append(float(roc_auc_score(y_dev_c[tei], p)))
        exp3_cpcv[nm] = {"brier_mean": float(np.mean(bs)), "brier_sd": float(np.std(bs)), "bss_mean": float(np.mean(bss)), "pr_auc": float(np.mean(pr)), "roc_auc": float(np.mean(roc))}

    y_tr_c, y_val_c, y_vo_c = df.loc[m_tr, "y_tail_next"].to_numpy(int), df.loc[m_val, "y_tail_next"].to_numpy(int), df_vo["y_tail_next"].to_numpy(int)
    clf_sig = fit_lgb_cls(X_tr, y_tr_c, X_val, y_val_c)
    p_vo_raw = np.clip(clf_sig.predict_proba(X_vo)[:, 1], 1e-6, 1.0 - 1e-6)
    p_vo_platt = PlattCalibrator().fit(p_vo_raw[:n_val], y_vo_c[:n_val]).predict(p_vo_raw)
    p_vo_iso = IsotonicCalibrator().fit(p_vo_raw[:n_val], y_vo_c[:n_val]).predict(p_vo_raw)
    p_vo_on = OnlineLogitCalibrator(lr_base=0.015, lr_stress=0.060).run_online(p_vo_raw, y_vo_c, stress_vo)

    y_oos_c = y_vo_c[is_oos]
    exp3_cal = {}
    for sn, mk in splits_oos.items():
        exp3_cal[sn] = {}
        for cn, pv in [("Raw Sig-LGBM", p_vo_raw), ("Static Platt", p_vo_platt), ("Static Isotonic", p_vo_iso), ("Online RM-Platt", p_vo_on)]:
            pm, ym = pv[is_oos][mk], y_oos_c[mk]
            ec = expected_calibration_error(ym, pm, n_bins=15)
            exp3_cal[sn][cn] = {
                "brier": brier_score(ym, pm), "bss": brier_skill_score(ym, pm),
                "ece": float(ec["ece"]), "logloss": float(log_loss(ym, np.clip(pm, 1e-6, 1 - 1e-6))),
                "pr_auc": float(average_precision_score(ym, pm)),
            }

    # ==========================================================================
    # EXP 4: MULTI-HORIZON 95% DYNAMIC CONFORMAL VaR (5m h=1 & 1h h=12)
    # ==========================================================================
    r_all = df["bar_ret"].to_numpy(float)
    ewma_v = np.empty(len(df))
    ewma_v[0] = float(np.var(r_all[m_tr]))
    for i in range(1, len(df)):
        ewma_v[i] = 0.94 * ewma_v[i - 1] + 0.06 * (r_all[i] ** 2)

    # 4A: 5-minute (h=1) 95% VaR
    reg_5m = fit_lgb_reg(X_tr, df.loc[m_tr, "y_log_rv_next"].to_numpy(float), X_val, df.loc[m_val, "y_log_rv_next"].to_numpy(float))
    vol_vo_5m = np.exp(0.5 * reg_5m.predict(X_vo))
    loss_vo_5m = -df_vo["y_ret_next"].to_numpy(float)
    z_vo_5m = loss_vo_5m / np.maximum(vol_vo_5m, 1e-6)
    q0_5m = float(np.quantile(z_vo_5m[:n_val], min(1.0, np.ceil((n_val + 1) * 0.95) / n_val), method="higher"))
    ni_v, z0_v = np.full(n_val, -1e6), np.zeros(n_val)
    ni_o, z0_o = np.full(int(np.sum(is_oos)), -1e6), np.zeros(int(np.sum(is_oos)))
    _, aci5_hi, _ = ACIConformal(0.05, 0.01, 576).run_online(z_vo_5m[:n_val], ni_v, z0_v, z_vo_5m[is_oos], ni_o, z0_o)
    ts5_q, _ = TwoTimeScaleDPID(TSDPIDConfig(alpha=0.05, delay=1, eta_calm=0.04, eta_burst=0.20, lam_decay=0.95, v_clip=(-0.5, 2.5), early_breach=False)).run_onesided_quantile(z_vo_5m, q0_5m, stress_vo)

    vol_oos_5m, loss_oos_5m = vol_vo_5m[is_oos], loss_vo_5m[is_oos]
    var_5m = {
        "EWMA-Normal 5m": 1.64485 * np.sqrt(ewma_v[m_oos]),
        "Sig-LGBM Gauss 5m": 1.64485 * vol_oos_5m,
        "Split CQR 5m": q0_5m * vol_oos_5m,
        "ACI Conformal 5m": aci5_hi * vol_oos_5m,
        "Sig-TS-DPID 5m": ts5_q[is_oos] * vol_oos_5m,
    }

    # 4B: 1-hour (h=12) 95% VaR
    reg_1h = fit_lgb_reg(X_tr, y_tr_1h, X_val, y_val_1h)
    vol_vo_1h = np.exp(0.5 * reg_1h.predict(X_vo)) * np.sqrt(H)
    loss_vo_1h = -df_vo["y_ret_1h"].to_numpy(float)
    z_vo_1h = loss_vo_1h / np.maximum(vol_vo_1h, 1e-6)
    q0_1h = float(np.quantile(z_vo_1h[:n_val], min(1.0, np.ceil((n_val + 1) * 0.95) / n_val), method="higher"))
    ts1h_q, _ = TwoTimeScaleDPID(TSDPIDConfig(alpha=0.05, delay=H, eta_calm=0.20, eta_burst=1.80, lam_decay=0.98, v_clip=(-0.5, 3.0), early_breach=False)).run_onesided_quantile(z_vo_1h, q0_1h, stress_vo)
    qt_fast_q, _ = TwoTimeScaleDPID(TSDPIDConfig(alpha=0.05, delay=H, eta_calm=1.50, eta_burst=0.0, lam_decay=0.98, early_breach=False)).run_onesided_quantile(z_vo_1h, q0_1h, stress_vo)

    vol_oos_1h, loss_oos_1h = vol_vo_1h[is_oos], loss_vo_1h[is_oos]
    var_1h = {
        "EWMA-Normal 1h": 1.64485 * np.sqrt(ewma_v[m_oos] * H),
        "Sig-LGBM Gauss 1h": 1.64485 * vol_oos_1h,
        "Split CQR 1h": q0_1h * vol_oos_1h,
        "Delayed Rolling 1h": run_delayed_rolling_var(z_vo_1h, H, 576, 0.05)[is_oos] * vol_oos_1h,
        "Fixed QT (1.50) 1h": qt_fast_q[is_oos] * vol_oos_1h,
        "Sig-TS-DPID 1h": ts1h_q[is_oos] * vol_oos_1h,
    }

    def eval_var(vdict, loss_vec):
        out = {}
        for sn, mk in splits_oos.items():
            rw = 144 if sn == "Aug_Crash_1_5" else 288
            out[sn] = {}
            for nm, vh in vdict.items():
                lm, vm = loss_vec[mk], vh[mk]
                viol = (lm > vm).astype(int)
                ch = christoffersen_test(viol, alpha=0.05)
                cs = np.cumsum(np.insert(viol.astype(float), 0, 0.0))
                mlv = float(np.max((cs[rw:] - cs[:-rw]) / rw)) * 100.0
                pin = float(np.mean(np.maximum(0.95 * (lm - vm), -0.05 * (lm - vm)))) * 1e4
                out[sn][nm] = {
                    "viol_pct": ch["violation_rate"] * 100.0, "max_loc_viol_pct": mlv,
                    "p_uc": ch["p_uc"], "p_ind": ch["p_ind"], "p_cc": ch["p_cc"],
                    "mean_var_bps": float(np.mean(vm) * 1e4), "pinball_bps": pin,
                }
        return out

    exp4 = {"var_5m": eval_var(var_5m, loss_oos_5m), "var_1h": eval_var(var_1h, loss_oos_1h)}

    # Save locked JSON + plotting cache (.npz) for exact figure generation
    payload = {
        "meta": {"n_bars": len(df), "cp_gate_p90": cp_gate, "w1_gate_p90": w1_gate, "n_sig_features": len(SIG_COLS)},
        "exp1_pathsig": exp1, "exp2_1h_conformal": exp2, "exp2_dm_winkler": exp2_dm,
        "exp3_cpcv": exp3_cpcv, "exp3_calibration": exp3_cal, "exp4_var": exp4,
    }
    (RES_DIR / "paper3_final.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save Aug 1-7 slice & reliability vectors for 300 DPI figures
    aug_w = np.asarray((df_oos.index >= "2024-08-01") & (df_oos.index < "2024-08-07"), dtype=bool)
    np.savez_compressed(
        RES_DIR / "paper3_plot_cache.npz",
        ts_aug_ns=df_oos.index[aug_w].view("int64"),
        y_1h_aug=y_oos_1h[aug_w],
        split_lo_aug=iv_1h["Asym Split CQR"][0][aug_w],
        split_hi_aug=iv_1h["Asym Split CQR"][1][aug_w],
        roll_lo_aug=iv_1h["Delayed Rolling"][0][aug_w],
        roll_hi_aug=iv_1h["Delayed Rolling"][1][aug_w],
        ours_lo_aug=rlo[aug_w],
        ours_hi_aug=rhi[aug_w],
        u_hi_aug=ts_diag["u_hi"][is_oos][aug_w],
        v_hi_aug=ts_diag["v_hi"][is_oos][aug_w],
        eb_aug=ts_diag["early_breaches"][is_oos][aug_w],
        stress_aug=stress_vo[is_oos][aug_w],
        y_c_crash=y_oos_c[idx_crash],
        p_raw_crash=p_vo_raw[is_oos][idx_crash],
        p_platt_crash=p_vo_platt[is_oos][idx_crash],
        p_iso_crash=p_vo_iso[is_oos][idx_crash],
        p_on_crash=p_vo_on[is_oos][idx_crash],
    )

    # Compact executive report
    lines = [f"=== PAPER 3 FINAL LOCKED BENCHMARKS ({time.perf_counter() - t0:.1f}s) ==="]
    lines.append("\n[EXP 1] Path Signatures + asinh Stabilization:")
    for hl in ("h1_5m", "h12_1h"):
        d = exp1[hl]
        lines.append(f"  {hl}: HAR-Micro Ridge={d['HAR-Micro (Ridge)']['rmse_oos']:.4f} | Raw-Sig={d['Raw-Sig (Ridge)']['rmse_oos']:.4f} (Crash {d['Raw-Sig (Ridge)']['rmse_crash']:.3f}) | "
                     f"asinh-Sig Ridge={d['asinh-Sig (Ridge)']['rmse_oos']:.4f} (DM={d['dm_ridge_asinh_vs_micro']['dm_stat']:+.2f}, p={d['dm_ridge_asinh_vs_micro']['p_value']:.1e})")
        lines.append(f"  {hl}: HAR-Micro LGBM={d['HAR-Micro (LGBM)']['rmse_oos']:.4f} | asinh-Sig LGBM={d['asinh-Sig (LGBM)']['rmse_oos']:.4f} "
                     f"(DM={d['dm_lgbm_asinh_vs_micro']['dm_stat']:+.2f}, p={d['dm_lgbm_asinh_vs_micro']['p_value']:.1e})")

    lines.append("\n[EXP 2] 1h log-RV 90% Intervals (Sig-TS-DPID vs Key Baselines):")
    for sn in ("Aug_Full", "Aug_Crash_1_5", "Sep_Stat"):
        lines.append(f"  -- {sn} --")
        for nm in ("Raw Sig-LGBM QR", "Asym Split CQR", "Delayed Rolling", "Delayed NexCP", "Naive Delayed ACI", "Fixed QT (0.15)", "Fixed QT (0.75)", "Single-Int (Ratchet)", "Sig-TS-DPID (Ours)"):
            v = exp2[sn][nm]
            lines.append(f"    {nm:20s} | Cov={v['marginal_coverage']*100:5.2f}% | WLoc={v['worst_local_coverage']*100:5.1f}% | Strk={int(v['max_miscoverage_streak']):2d} | W={v['mean_width']:.3f} | Wink={v['winkler_score']:.3f}")

    lines.append("\n[EXP 3] CPCV (15 paths) & Crash Calibration:")
    for nm, v in exp3_cpcv.items():
        lines.append(f"  CPCV {nm:17s} | Brier={v['brier_mean']:.4f}+/-{v['brier_sd']:.4f} | BSS={v['bss_mean']:.3f} | PR={v['pr_auc']:.4f} | ROC={v['roc_auc']:.4f}")
    for sn in ("Aug_Full", "Aug_Crash_1_5", "Sep_Stat"):
        r, pl, iso, on = (exp3_cal[sn][k] for k in ("Raw Sig-LGBM", "Static Platt", "Static Isotonic", "Online RM-Platt"))
        lines.append(f"  Cal {sn:13s} | ECE: Raw={r['ece']:.4f} | Platt={pl['ece']:.4f} | Iso={iso['ece']:.4f} | OnlineRM={on['ece']:.4f} (Brier={on['brier']:.4f})")

    lines.append("\n[EXP 4A] 5m (h=1) 95% Dynamic Conformal VaR:")
    for sn in ("Aug_Full", "Aug_Crash_1_5", "Sep_Stat"):
        lines.append(f"  -- {sn} --")
        for nm, v in exp4["var_5m"][sn].items():
            lines.append(f"    {nm:18s} | Viol={v['viol_pct']:5.2f}% | p_UC={v['p_uc']:.3f} | p_CC={v['p_cc']:.3f} | VaR={v['mean_var_bps']:5.1f} | Pin={v['pinball_bps']:.3f}")

    lines.append("\n[EXP 4B] 1h (h=12) 95% Dynamic Conformal VaR:")
    for sn in ("Aug_Full", "Aug_Crash_1_5", "Sep_Stat"):
        lines.append(f"  -- {sn} --")
        for nm, v in exp4["var_1h"][sn].items():
            lines.append(f"    {nm:18s} | Viol={v['viol_pct']:5.2f}% | MaxLocV={v['max_loc_viol_pct']:4.1f}% | p_UC={v['p_uc']:.3f} | VaR={v['mean_var_bps']:5.1f} | Pin={v['pinball_bps']:.3f}")

    rep = "\n".join(lines)
    (RES_DIR / "paper3_final_report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=rep.encode("utf-8"), check=True,
    )
    print("\n>>> PAPER 3 FINAL LOCKED REPORT COPIED — Press Ctrl+V <<<")


if __name__ == "__main__":
    main()
