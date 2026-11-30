from __future__ import annotations
import subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd

from qmlab.econometrics.drift_watch.wasserstein import WassersteinKernel
from qmlab.econometrics.regime_shift.detector import BOCPDDetector
from qmlab.econometrics.regime_shift.models import NIGPrior
from qmlab.validation.stat_tests import check_causal_leakage
from qmlab.volatility.signature_features import extract_bar_signatures

DATA_DIR = Path.home() / "Projects/amm-dr-rl/data/monthly"
OUT_DIR = Path("papers/paper03_sig_raci/results")
MONTHS = ["04", "05", "06", "07", "08", "09"]
BAR_SEC = 300


def _roll_mean_causal(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        s = max(0, i - w + 1)
        out[i] = (cs[i + 1] - cs[s]) / float(i - s + 1)
    return out


def compute_scalar_and_telemetry(
    log_rv: np.ndarray,
    bar_ret: np.ndarray,
    jump_ratio: np.ndarray,
    log_qvol: np.ndarray,
    tick_imb: np.ndarray,
    mu_tr: float,
    sd_tr: float,
) -> dict[str, np.ndarray]:
    z_rv = (log_rv - mu_tr) / max(sd_tr, 1e-8)

    # Strictly causal BOCPD on train-standardized 5m log-RV
    det = BOCPDDetector(
        hazard_rate=144.0,
        prior=NIGPrior(mu=0.0, kappa=1.0, alpha=2.0, beta=1.0),
        max_run_length=250,
        cp_threshold=0.5,
    )
    n = len(log_rv)
    cp_prob = np.zeros(n, dtype=np.float64)
    for t in range(n):
        st = det.update(float(z_rv[t]))
        cp_prob[t] = float(np.sum(st.run_length_probabilities[:6]))

    # Strictly causal one-sided 1-Wasserstein shift (1h current vs 1h lagged 6h ago)
    w_cur, lag_ref = 12, 72
    w1_shift = np.zeros(n, dtype=np.float64)
    for t in range(lag_ref + w_cur, n):
        cur = z_rv[t - w_cur + 1 : t + 1]
        ref = z_rv[t - lag_ref - w_cur + 1 : t - lag_ref + 1]
        if float(np.mean(cur)) > float(np.mean(ref)):
            w1_shift[t] = float(
                WassersteinKernel.distance_equal_length_sorted(np.sort(cur), np.sort(ref))
            )

    return {
        "log_rv_1": log_rv,
        "log_rv_3": _roll_mean_causal(log_rv, 3),
        "log_rv_12": _roll_mean_causal(log_rv, 12),
        "log_rv_72": _roll_mean_causal(log_rv, 72),
        "log_rv_288": _roll_mean_causal(log_rv, 288),
        "jump_ratio": jump_ratio,
        "bar_ret": bar_ret,
        "abs_ret": np.abs(bar_ret),
        "neg_ret": np.minimum(bar_ret, 0.0),
        "log_qvol": log_qvol,
        "tick_imb": tick_imb,
        "cp_prob": cp_prob,
        "w1_shift": w1_shift,
    }


def main() -> None:
    t0 = time.perf_counter()
    bar_ts, bar_month = [], []
    log_rv_list, bar_ret_list, jump_list, qvol_list, imb_list = [], [], [], [], []
    sig_chunks, sig_names = [], None

    for m in MONTHS:
        df = pd.read_parquet(DATA_DIR / f"ETHUSDC_1s_2024-{m}.parquet")
        n_bars = len(df) // BAR_SEC
        n_use = n_bars * BAR_SEC
        close = df["close"].to_numpy(np.float64)[:n_use].reshape(n_bars, BAR_SEC)
        qvol = df["quote_vol"].to_numpy(np.float64)[:n_use].reshape(n_bars, BAR_SEC)
        ts_end = df.index[:n_use].to_numpy()[BAR_SEC - 1 :: BAR_SEC]

        log_p = np.log(np.maximum(close, 1e-12))
        r1 = np.diff(log_p, axis=1)  # (n_bars, 299)
        rv = np.sum(r1 ** 2, axis=1)
        bv = (np.pi / 2.0) * np.sum(np.abs(r1[:, 1:]) * np.abs(r1[:, :-1]), axis=1)
        jump = np.maximum(rv - bv, 0.0) / np.maximum(rv, 1e-12)

        log_rv = np.log(np.maximum(rv, 1e-12))
        bret = log_p[:, -1] - log_p[:, 0]
        lqvol = np.log1p(np.sum(np.maximum(qvol, 0.0), axis=1))
        s_vol = np.sign(r1) * np.log1p(np.maximum(qvol[:, 1:], 0.0))
        imb = np.sum(s_vol, axis=1) / np.maximum(np.sum(np.abs(s_vol), axis=1), 1e-8)

        s_feats, s_names = extract_bar_signatures(
            close, qvol, depth=3, subsample=5, include_depth3_diag=True
        )
        sig_names = s_names
        sig_chunks.append(s_feats)

        bar_ts.append(pd.DatetimeIndex(ts_end))
        bar_month.extend([f"2024-{m}"] * n_bars)
        log_rv_list.append(log_rv)
        bar_ret_list.append(bret)
        jump_list.append(jump)
        qvol_list.append(lqvol)
        imb_list.append(imb)

    ts_all = bar_ts[0].append(bar_ts[1:])
    month_arr = np.array(bar_month)
    log_rv_all = np.concatenate(log_rv_list)
    bret_all = np.concatenate(bar_ret_list)
    jump_all = np.concatenate(jump_list)
    qvol_all = np.concatenate(qvol_list)
    imb_all = np.concatenate(imb_list)
    sig_all = np.vstack(sig_chunks)

    # Strictly train-only (Apr-Jun) normalization constants & tail threshold
    tr_mask = np.isin(month_arr, ["2024-04", "2024-05", "2024-06"])
    mu_tr = float(np.mean(log_rv_all[tr_mask]))
    sd_tr = float(np.std(log_rv_all[tr_mask]))
    tail_thresh = float(np.quantile(log_rv_all[tr_mask], 0.90))

    cols = compute_scalar_and_telemetry(
        log_rv_all, bret_all, jump_all, qvol_all, imb_all, mu_tr, sd_tr
    )

    # Automated Leakage Guard (#90) on 1,000-bar slice
    def _causal_probe(x_raw: np.ndarray) -> np.ndarray:
        z = np.zeros_like(x_raw)
        d = compute_scalar_and_telemetry(x_raw, z, z, z, z, mu_tr, sd_tr)
        return np.column_stack([d["log_rv_12"], d["log_rv_288"], d["cp_prob"], d["w1_shift"]])

    lg = check_causal_leakage(_causal_probe, log_rv_all[:1000], shock_idx=600)
    assert lg["passed"], f"Leakage Guard FAILED: {lg}"

    hours = ts_all.hour.to_numpy(np.float64) + ts_all.minute.to_numpy(np.float64) / 60.0
    out_df = pd.DataFrame(cols, index=ts_all)
    out_df["sin_hour"] = np.sin(2.0 * np.pi * hours / 24.0)
    out_df["cos_hour"] = np.cos(2.0 * np.pi * hours / 24.0)
    for j, nm in enumerate(sig_names):
        out_df[nm] = sig_all[:, j]

    out_df["month"] = month_arr
    out_df["y_log_rv_next"] = np.roll(log_rv_all, -1)
    out_df["y_ret_next"] = np.roll(bret_all, -1)
    out_df["y_tail_next"] = (out_df["y_log_rv_next"] > tail_thresh).astype(np.int64)
    out_df = out_df.iloc[:-1].copy()  # drop final bar with no next-bar target

    out_path = OUT_DIR / "dataset_5m.parquet"
    out_df.to_parquet(out_path)

    split_counts = out_df["month"].value_counts().sort_index().to_dict()
    aug_cp = float(out_df.loc[out_df["month"] == "2024-08", "cp_prob"].max())
    aug_w1 = float(out_df.loc[out_df["month"] == "2024-08", "w1_shift"].max())
    rep = "\n".join([
        f"=== PAPER 3 DATASET BUILT ({time.perf_counter() - t0:.1f}s) ===",
        f"Saved         : {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)",
        f"Shape         : {out_df.shape[0]:,} bars x {out_df.shape[1]} cols (NaNs={int(out_df.isna().sum().sum())})",
        f"Leakage Guard : PASSED={lg['passed']} | max_prefix_diff={lg['max_prefix_diff']:.2e}",
        f"Train stats   : mu_log_rv={mu_tr:.4f}, sd_log_rv={sd_tr:.4f}, p90_tail_thresh={tail_thresh:.4f}",
        f"Tail rate     : train={out_df.loc[out_df['month'].isin(['2024-04','2024-05','2024-06']), 'y_tail_next'].mean():.3f} | "
        f"jul={out_df.loc[out_df['month']=='2024-07', 'y_tail_next'].mean():.3f} | "
        f"aug={out_df.loc[out_df['month']=='2024-08', 'y_tail_next'].mean():.3f} | "
        f"sep={out_df.loc[out_df['month']=='2024-09', 'y_tail_next'].mean():.3f}",
        f"Aug telemetry : max_cp_prob={aug_cp:.4f} | max_w1_shift={aug_w1:.4f}",
        f"Month bars    : {split_counts}",
    ])
    print(rep)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=rep.encode("utf-8"), check=True,
    )
    print("\n>>> DATASET AUDIT COPIED — Press Ctrl+V <<<")


if __name__ == "__main__":
    main()
