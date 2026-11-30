from __future__ import annotations
import json, subprocess, time, warnings
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qmlab.dro.conformal_timeseries import (
    ACIConformal, NexCPConformal, RACIConfig, RACIConformal, RollingCQR, SplitCQR, interval_metrics,
)
from qmlab.validation.calibration import (
    IsotonicCalibrator, PlattCalibrator, brier_score, brier_skill_score, expected_calibration_error,
)
from qmlab.validation.cpcv_validator import CombinatorialPurgedCV
from qmlab.validation.stat_tests import christoffersen_test, diebold_mariano_test, kupiec_pof_test

warnings.filterwarnings("ignore")
RES_DIR = Path("papers/paper03_sig_raci/results")

HAR_COLS = ["log_rv_1", "log_rv_3", "log_rv_12", "log_rv_72", "log_rv_288"]
MICRO_COLS = HAR_COLS + ["jump_ratio", "bar_ret", "abs_ret", "neg_ret", "log_qvol", "tick_imb", "sin_hour", "cos_hour"]


def fit_lgbm_qr(X_tr, y_tr, X_val, y_val, alpha_q: float, seed: int = 42):
    m = lgb.LGBMRegressor(
        objective="quantile", alpha=alpha_q, n_estimators=400, learning_rate=0.04,
        num_leaves=31, min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=-1, verbose=-1,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def fit_lgbm_reg(X_tr, y_tr, X_val, y_val, seed: int = 42):
    m = lgb.LGBMRegressor(
        objective="regression", n_estimators=400, learning_rate=0.04,
        num_leaves=31, min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=-1, verbose=-1,
    )
    m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def fit_lgbm_cls(X_tr, y_tr, X_val=None, y_val=None, seed: int = 42):
    m = lgb.LGBMClassifier(
        objective="binary", n_estimators=300, learning_rate=0.04,
        num_leaves=31, min_child_samples=60, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=-1, verbose=-1,
    )
    if X_val is not None:
        m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(40, verbose=False)])
    else:
        m.fit(X_tr, y_tr)
    return m


def winkler_vec(y, lo, hi, alpha=0.10):
    return (hi - lo) + (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_parquet(RES_DIR / "dataset_5m.parquet")
    sig_cols = [c for c in df.columns if c.startswith(("sig1_", "sig2_", "levy_", "sig3_"))]
    all_cols = MICRO_COLS + sig_cols

    m_tr = df["month"].isin(["2024-04", "2024-05", "2024-06"]).to_numpy()
    m_val = (df["month"] == "2024-07").to_numpy()
    m_oos = df["month"].isin(["2024-08", "2024-09"]).to_numpy()

    df_oos = df.loc[m_oos]
    idx_aug = (df_oos["month"] == "2024-08").to_numpy()
    idx_sep = (df_oos["month"] == "2024-09").to_numpy()
    idx_crash = np.asarray((df_oos.index >= "2024-08-01") & (df_oos.index < "2024-08-06"), dtype=bool)

    y_tr = df.loc[m_tr, "y_log_rv_next"].to_numpy(float)
    y_val = df.loc[m_val, "y_log_rv_next"].to_numpy(float)
    y_oos = df_oos["y_log_rv_next"].to_numpy(float)

    # ==========================================================================
    # EXP 1A: POINT FORECASTING & PATH SIGNATURE ABLATION (OOS Aug+Sep)
    # ==========================================================================
    point_models = {
        "HAR-RV (OLS)": (HAR_COLS, make_pipeline(StandardScaler(), Ridge(alpha=1e-4))),
        "HAR-Micro (Ridge)": (MICRO_COLS, make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
        "Sig-Ridge (PathSig)": (all_cols, make_pipeline(StandardScaler(), Ridge(alpha=50.0))),
    }
    exp1a, point_preds = {}, {}
    for name, (cols, mdl) in point_models.items():
        mdl.fit(df.loc[m_tr, cols].to_numpy(float), y_tr)
        p = mdl.predict(df_oos[cols].to_numpy(float))
        point_preds[name] = p
        exp1a[name] = {
            "rmse_oos": float(np.sqrt(np.mean((y_oos - p) ** 2))),
            "mae_oos": float(np.mean(np.abs(y_oos - p))),
            "rmse_crash": float(np.sqrt(np.mean((y_oos[idx_crash] - p[idx_crash]) ** 2))),
            "r2_oos": float(1.0 - np.sum((y_oos - p) ** 2) / np.sum((y_oos - np.mean(y_oos)) ** 2)),
        }

    for name, cols in [("HAR-Micro LGBM", MICRO_COLS), ("Sig-LGBM (PathSig)", all_cols)]:
        mdl = fit_lgbm_reg(df.loc[m_tr, cols].to_numpy(float), y_tr, df.loc[m_val, cols].to_numpy(float), y_val)
        p = mdl.predict(df_oos[cols].to_numpy(float))
        point_preds[name] = p
        exp1a[name] = {
            "rmse_oos": float(np.sqrt(np.mean((y_oos - p) ** 2))),
            "mae_oos": float(np.mean(np.abs(y_oos - p))),
            "rmse_crash": float(np.sqrt(np.mean((y_oos[idx_crash] - p[idx_crash]) ** 2))),
            "r2_oos": float(1.0 - np.sum((y_oos - p) ** 2) / np.sum((y_oos - np.mean(y_oos)) ** 2)),
        }

    dm_sig_lgbm = diebold_mariano_test((y_oos - point_preds["Sig-LGBM (PathSig)"]) ** 2, (y_oos - point_preds["HAR-Micro LGBM"]) ** 2, h=1)
    dm_sig_ridge = diebold_mariano_test((y_oos - point_preds["Sig-Ridge (PathSig)"]) ** 2, (y_oos - point_preds["HAR-Micro (Ridge)"]) ** 2, h=1)

    # ==========================================================================
    # EXP 1B: 90% INTERVAL FORECASTING & CONFORMAL LAYER COMPARISON (alpha=0.10)
    # ==========================================================================
    Xtr_a, Xval_a, Xoos_a = df.loc[m_tr, all_cols].to_numpy(float), df.loc[m_val, all_cols].to_numpy(float), df_oos[all_cols].to_numpy(float)
    q05 = fit_lgbm_qr(Xtr_a, y_tr, Xval_a, y_val, 0.05)
    q95 = fit_lgbm_qr(Xtr_a, y_tr, Xval_a, y_val, 0.95)
    lo_val, hi_val = q05.predict(Xval_a), q95.predict(Xval_a)
    lo_oos, hi_oos = q05.predict(Xoos_a), q95.predict(Xoos_a)

    cp_oos = df_oos["cp_prob"].to_numpy(float)
    w1_oos = df_oos["w1_shift"].to_numpy(float)
    z_zeros = np.zeros_like(cp_oos)

    intervals = {}
    intervals["Raw Sig-LGBM QR"] = (lo_oos, hi_oos)
    intervals["Split CQR"] = SplitCQR(0.10).fit(y_val, lo_val, hi_val).predict(lo_oos, hi_oos)
    intervals["Rolling CQR (48h)"] = RollingCQR(0.10, 576).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos)
    intervals["NexCP (rho=0.99)"] = NexCPConformal(0.10, 0.99, 576).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos)
    intervals["ACI (gamma=0.005)"] = ACIConformal(0.10, 0.005, 576).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos)[:2]
    intervals["ACI (gamma=0.050)"] = ACIConformal(0.10, 0.050, 576).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos)[:2]

    cfg_full = RACIConfig(alpha=0.10, window=576, gamma_min=0.008, gamma_max=0.060, rho_calm=0.995, rho_min=0.85, beta_cp=0.45, beta_w1=0.10, gamma_ema=0.15)
    intervals["Abl: RACI-BOCPD Only"] = RACIConformal(cfg_full).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos, cp_oos, z_zeros)[:2]
    intervals["Abl: RACI-W1 Only"] = RACIConformal(cfg_full).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos, z_zeros, w1_oos)[:2]
    raci_lo, raci_hi, raci_diag = RACIConformal(cfg_full).run_online(y_val, lo_val, hi_val, y_oos, lo_oos, hi_oos, cp_oos, w1_oos)
    intervals["Sig-RACI (Ours)"] = (raci_lo, raci_hi)

    splits_oos = {"Aug_Full": idx_aug, "Aug_Crash_1_5": idx_crash, "Sep_Stat": idx_sep}
    exp1b = {}
    for sname, mask in splits_oos.items():
        rw = 144 if sname == "Aug_Crash_1_5" else 288
        exp1b[sname] = {
            mname: interval_metrics(y_oos[mask], lo[mask], hi[mask], alpha=0.10, roll_window=rw)
            for mname, (lo, hi) in intervals.items()
        }

    # Diebold-Mariano on Winkler Score (Sig-RACI vs baselines on Aug_Full & Aug_Crash_1_5)
    dm_winkler = {}
    w_raci_aug = winkler_vec(y_oos[idx_aug], raci_lo[idx_aug], raci_hi[idx_aug])
    w_raci_cr = winkler_vec(y_oos[idx_crash], raci_lo[idx_crash], raci_hi[idx_crash])
    for base in ["Raw Sig-LGBM QR", "Split CQR", "Rolling CQR (48h)", "NexCP (rho=0.99)", "ACI (gamma=0.005)", "ACI (gamma=0.050)"]:
        blo, bhi = intervals[base]
        dm_winkler[base] = {
            "aug_full": diebold_mariano_test(w_raci_aug, winkler_vec(y_oos[idx_aug], blo[idx_aug], bhi[idx_aug]), h=1),
            "aug_crash": diebold_mariano_test(w_raci_cr, winkler_vec(y_oos[idx_crash], blo[idx_crash], bhi[idx_crash]), h=1),
        }

    # ==========================================================================
    # EXP 2: CPCV (#81) & PROBABILITY CALIBRATION (#86) FOR TAIL VOLATILITY
    # ==========================================================================
    m_dev = df["month"].isin(["2024-04", "2024-05", "2024-06", "2024-07"]).to_numpy()
    df_dev = df.loc[m_dev]
    y_dev_cls = df_dev["y_tail_next"].to_numpy(int)
    cpcv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2, purge_bars=12, embargo_bars=12)

    cpcv_res = {}
    for mname, cols, is_lr in [("Logistic (HAR)", HAR_COLS, True), ("LGBM (HAR-Micro)", MICRO_COLS, False), ("LGBM (Sig+Micro)", all_cols, False)]:
        X_dev = df_dev[cols].to_numpy(float)
        briers, bsss, prs, rocs = [], [], [], []
        for tr_i, te_i in cpcv.split(len(df_dev)):
            if is_lr:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
                clf.fit(X_dev[tr_i], y_dev_cls[tr_i])
            else:
                clf = fit_lgbm_cls(X_dev[tr_i], y_dev_cls[tr_i])
            p = clf.predict_proba(X_dev[te_i])[:, 1]
            briers.append(brier_score(y_dev_cls[te_i], p))
            bsss.append(brier_skill_score(y_dev_cls[te_i], p))
            prs.append(float(average_precision_score(y_dev_cls[te_i], p)))
            rocs.append(float(roc_auc_score(y_dev_cls[te_i], p)))
        cpcv_res[mname] = {
            "brier_mean": float(np.mean(briers)), "brier_sd": float(np.std(briers)),
            "bss_mean": float(np.mean(bsss)), "pr_auc_mean": float(np.mean(prs)), "roc_auc_mean": float(np.mean(rocs)),
        }

    # OOS Calibration (fit model on Apr-Jun, calibrators on Jul, test on Aug & Sep)
    y_tr_c = df.loc[m_tr, "y_tail_next"].to_numpy(int)
    y_val_c = df.loc[m_val, "y_tail_next"].to_numpy(int)
    y_oos_c = df_oos["y_tail_next"].to_numpy(int)

    clf_sig = fit_lgbm_cls(Xtr_a, y_tr_c, Xval_a, y_val_c)
    p_val_raw = clf_sig.predict_proba(Xval_a)[:, 1]
    p_oos_raw = clf_sig.predict_proba(Xoos_a)[:, 1]
    p_oos_platt = PlattCalibrator().fit(p_val_raw, y_val_c).predict(p_oos_raw)
    p_oos_iso = IsotonicCalibrator().fit(p_val_raw, y_val_c).predict(p_oos_raw)

    cal_oos = {}
    for sname, mask in [("Aug_Full", idx_aug), ("Sep_Stat", idx_sep)]:
        cal_oos[sname] = {}
        for cname, probs in [("Raw Sig-LGBM", p_oos_raw), ("Platt Scaled", p_oos_platt), ("Isotonic Cal", p_oos_iso)]:
            pm, ym = probs[mask], y_oos_c[mask]
            cal_oos[sname][cname] = {
                "brier": brier_score(ym, pm),
                "bss": brier_skill_score(ym, pm),
                "ece": float(expected_calibration_error(ym, pm, n_bins=15)["ece"]),
                "logloss": float(log_loss(ym, np.clip(pm, 1e-6, 1 - 1e-6))),
                "pr_auc": float(average_precision_score(ym, pm)),
            }

    # ==========================================================================
    # EXP 3: DOWNSTREAM 95% CONFORMAL DYNAMIC VaR (KUPIEC & CHRISTOFFERSEN)
    # ==========================================================================
    # Predict next-5m volatility sigma_hat via Sig-LGBM point model, conformalize left-tail loss (-r_{t+1} / sigma_hat)
    sig_reg = fit_lgbm_reg(Xtr_a, y_tr, Xval_a, y_val)
    vol_val = np.exp(0.5 * sig_reg.predict(Xval_a))
    vol_oos = np.exp(0.5 * sig_reg.predict(Xoos_a))
    loss_val = -df.loc[m_val, "y_ret_next"].to_numpy(float)
    loss_oos = -df_oos["y_ret_next"].to_numpy(float)

    # Normalized loss z_t = (-r_{t+1}) / sigma_hat_t; one-sided upper 95% bound via CQR with lo=-inf, hi=0
    z_val = loss_val / np.maximum(vol_val, 1e-6)
    z_oos = loss_oos / np.maximum(vol_oos, 1e-6)
    neg_inf_v, zero_v = np.full_like(z_val, -1e6), np.zeros_like(z_val)
    neg_inf_o, zero_o = np.full_like(z_oos, -1e6), np.zeros_like(z_oos)

    # EWMA RiskMetrics 95% Gaussian VaR baseline (strictly causal on bar returns)
    ewma_var = np.empty(len(df), dtype=float)
    r_all = df["bar_ret"].to_numpy(float)
    ewma_var[0] = float(np.var(r_all[m_tr]))
    for i in range(1, len(df)):
        ewma_var[i] = 0.94 * ewma_var[i - 1] + 0.06 * (r_all[i] ** 2)
    ewma_var95_oos = 1.64485 * np.sqrt(ewma_var[m_oos])

    _, split_z_hi = SplitCQR(0.05).fit(z_val, neg_inf_v, zero_v).predict(neg_inf_o, zero_o)
    _, aci_z_hi, _ = ACIConformal(0.05, 0.01, 576).run_online(z_val, neg_inf_v, zero_v, z_oos, neg_inf_o, zero_o)
    cfg_var = RACIConfig(alpha=0.05, window=576, gamma_min=0.005, gamma_max=0.040, rho_calm=0.995, rho_min=0.85, beta_cp=0.45, beta_w1=0.10, gamma_ema=0.15)
    _, raci_z_hi, _ = RACIConformal(cfg_var).run_online(z_val, neg_inf_v, zero_v, z_oos, neg_inf_o, zero_o, cp_oos, w1_oos)

    var_models = {
        "EWMA-Normal VaR": ewma_var95_oos,
        "Sig-LGBM Gaussian VaR": 1.64485 * vol_oos,
        "Split Conformal VaR": split_z_hi * vol_oos,
        "ACI Conformal VaR": aci_z_hi * vol_oos,
        "Sig-RACI Conformal VaR": raci_z_hi * vol_oos,
    }
    exp3 = {}
    for sname, mask in splits_oos.items():
        exp3[sname] = {}
        for vname, var_hat in var_models.items():
            lm, vm = loss_oos[mask], var_hat[mask]
            viol = (lm > vm).astype(int)
            ch = christoffersen_test(viol, alpha=0.05)
            pin95 = float(np.mean(np.maximum(0.95 * (lm - vm), -0.05 * (lm - vm)))) * 1e4
            exp3[sname][vname] = {
                "viol_rate_pct": ch["violation_rate"] * 100.0,
                "p_uc": ch["p_uc"], "p_ind": ch["p_ind"], "p_cc": ch["p_cc"],
                "mean_var_bps": float(np.mean(vm) * 1e4),
                "pinball_bps": pin95,
            }

    # Save full JSON + compact readable summary
    payload = {
        "exp1a_point": exp1a,
        "exp1a_dm": {"sig_lgbm_vs_har_lgbm": dm_sig_lgbm, "sig_ridge_vs_har_micro": dm_sig_ridge},
        "exp1b_conformal": exp1b,
        "exp1b_dm_winkler": dm_winkler,
        "exp2a_cpcv": cpcv_res,
        "exp2b_calibration": cal_oos,
        "exp3_var": exp3,
    }
    (RES_DIR / "paper3_benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [f"=== PAPER 3 (Sig-RACI) BENCHMARKS COMPLETED ({time.perf_counter() - t0:.1f}s) ==="]
    lines.append("\n[EXP 1A] Point Forecasting (OOS Aug+Sep log-RV):")
    for k, v in exp1a.items():
        lines.append(f"  {k:22s} | RMSE={v['rmse_oos']:.4f} | MAE={v['mae_oos']:.4f} | CrashRMSE={v['rmse_crash']:.4f} | R2={v['r2_oos']:.4f}")
    lines.append(f"  DM(Sig-LGBM vs HAR-LGBM): stat={dm_sig_lgbm['dm_stat']:.2f}, p={dm_sig_lgbm['p_value']:.2e} | "
                 f"DM(Sig-Ridge vs HAR-Micro): stat={dm_sig_ridge['dm_stat']:.2f}, p={dm_sig_ridge['p_value']:.2e}")

    for sname in ["Aug_Full", "Aug_Crash_1_5", "Sep_Stat"]:
        lines.append(f"\n[EXP 1B] 90% Conformal Intervals — {sname}:")
        for mname, v in exp1b[sname].items():
            lines.append(
                f"  {mname:21s} | Cov={v['marginal_coverage']*100:5.2f}% | WorstLoc={v['worst_local_coverage']*100:5.1f}% | "
                f"Streak={int(v['max_miscoverage_streak']):2d} | Width={v['mean_width']:.3f} | Winkler={v['winkler_score']:.3f}"
            )
    lines.append("\n[EXP 1B] DM Test on Winkler (Sig-RACI vs Baselines, negative = Sig-RACI better):")
    for b, dv in dm_winkler.items():
        lines.append(f"  vs {b:19s} | Aug: dm={dv['aug_full']['dm_stat']:+6.2f} (p={dv['aug_full']['p_value']:.2e}) | "
                     f"Crash: dm={dv['aug_crash']['dm_stat']:+6.2f} (p={dv['aug_crash']['p_value']:.2e})")

    lines.append("\n[EXP 2A] CPCV (15 paths, Apr-Jul) Tail-Volatility Classification:")
    for k, v in cpcv_res.items():
        lines.append(f"  {k:18s} | Brier={v['brier_mean']:.4f}+/-{v['brier_sd']:.4f} | BSS={v['bss_mean']:.3f} | PR-AUC={v['pr_auc_mean']:.4f} | ROC={v['roc_auc_mean']:.4f}")

    lines.append("\n[EXP 2B] OOS Calibration (Trained Apr-Jun, Calibrated Jul):")
    for sname in ["Aug_Full", "Sep_Stat"]:
        for k, v in cal_oos[sname].items():
            lines.append(f"  {sname:8s} {k:14s} | Brier={v['brier']:.4f} | BSS={v['bss']:.3f} | ECE={v['ece']:.4f} | LogLoss={v['logloss']:.4f} | PR-AUC={v['pr_auc']:.4f}")

    for sname in ["Aug_Full", "Aug_Crash_1_5", "Sep_Stat"]:
        lines.append(f"\n[EXP 3] 95% Dynamic Conformal VaR — {sname} (target viol=5.00%):")
        for vname, v in exp3[sname].items():
            lines.append(
                f"  {vname:22s} | Viol={v['viol_rate_pct']:5.2f}% | p_UC={v['p_uc']:.3f} | p_IND={v['p_ind']:.3f} | "
                f"p_CC={v['p_cc']:.3f} | MeanVaR={v['mean_var_bps']:5.1f}bps | Pinball={v['pinball_bps']:.3f}bps"
            )

    rep = "\n".join(lines)
    (RES_DIR / "paper3_summary.txt").write_text(rep, encoding="utf-8")
    print(rep)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=rep.encode("utf-8"), check=True,
    )
    print("\n>>> PAPER 3 BENCHMARKS COPIED — Press Ctrl+V <<<")


if __name__ == "__main__":
    main()
