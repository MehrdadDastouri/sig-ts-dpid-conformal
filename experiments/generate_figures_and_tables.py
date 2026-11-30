from __future__ import annotations
import json, subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qmlab.validation.calibration import expected_calibration_error

RES_DIR = Path("papers/paper03_sig_raci/results")
FIG_DIR = Path("papers/paper03_sig_raci/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1F3864"
TEAL = "#0E7C7B"
CRIMSON = "#C0392B"
AMBER = "#D97706"
SLATE = "#64748B"
PURPLE = "#6D28D9"


def main() -> None:
    data = json.loads((RES_DIR / "paper3_final.json").read_text(encoding="utf-8"))
    cache = np.load(RES_DIR / "paper3_plot_cache.npz")

    # ==========================================================================
    # FIG 1: Path Signature asinh Stabilization + 15-Path CPCV Comparison
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    e1_5m, e1_1h = data["exp1_pathsig"]["h1_5m"], data["exp1_pathsig"]["h12_1h"]
    labels = ["HAR-RV\n(OLS)", "HAR-Micro\n(Ridge)", "Raw-Sig\n(Ridge)", "asinh-Sig\n(Ridge)", "HAR-Micro\n(LGBM)", "asinh-Sig\n(LGBM)"]
    keys = ["HAR-RV (OLS)", "HAR-Micro (Ridge)", "Raw-Sig (Ridge)", "asinh-Sig (Ridge)", "HAR-Micro (LGBM)", "asinh-Sig (LGBM)"]

    x = np.arange(len(keys))
    w = 0.36
    v5 = [e1_5m[k]["rmse_oos"] for k in keys]
    v1 = [e1_1h[k]["rmse_oos"] for k in keys]
    b1 = ax1.bar(x - w / 2, v5, w, label="5m Ahead (h=1)", color=NAVY, alpha=0.90)
    b2 = ax1.bar(x + w / 2, v1, w, label="1h Ahead (h=12)", color=TEAL, alpha=0.90)
    b1[2].set_color(CRIMSON)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylabel("Out-of-Sample RMSE (Aug–Sep 2024)")
    ax1.set_title("(a) Path Signatures & asinh Stabilization")
    ax1.set_ylim(0.55, 0.78)
    ax1.annotate("Raw-Sig Crash\nBlow-up (1.625)", xy=(2 - w / 2, 0.742), xytext=(0.45, 0.745),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1), fontsize=8.0, color=CRIMSON, fontweight="bold")
    ax1.annotate("DM=-4.68\np=2.9e-6", xy=(3 - w / 2, 0.597), xytext=(2.45, 0.652),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=7.8, color=NAVY, fontweight="bold")
    ax1.annotate("DM=-2.48\np=0.013", xy=(5 + w / 2, 0.590), xytext=(4.35, 0.652),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0), fontsize=7.8, color=TEAL, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: 15-Path CPCV Tail-Volatility Classification
    cp = data["exp3_cpcv"]
    ckeys = ["Logistic (HAR)", "LGBM (HAR-Micro)", "LGBM (asinh-Sig)"]
    clbls = ["Logistic\n(HAR)", "LGBM\n(HAR-Micro)", "LGBM\n(asinh-Sig)"]
    cx = np.arange(len(ckeys))
    pr_vals = [cp[k]["pr_auc"] for k in ckeys]
    bss_vals = [cp[k]["bss_mean"] for k in ckeys]
    ax2.bar(cx - 0.18, pr_vals, 0.34, label="PR-AUC (15-Path CPCV)", color=NAVY, alpha=0.90)
    ax2.bar(cx + 0.18, bss_vals, 0.34, label="Brier Skill Score (BSS)", color=AMBER, alpha=0.90)
    for i, (pv, bv) in enumerate(zip(pr_vals, bss_vals)):
        ax2.text(i - 0.18, pv + 0.008, f"{pv:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)
        ax2.text(i + 0.18, bv + 0.008, f"{bv:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#92400E")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(clbls, fontsize=8.8)
    ax2.set_ylim(0.30, 0.74)
    ax2.set_ylabel("Purged & Embargoed CPCV Score")
    ax2.set_title("(b) Tail-Volatility Classification (15-Path CPCV)")
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pathsig_asinh_ablation.png")
    plt.close(fig)

    # ==========================================================================
    # FIG 2: August 1-6, 2024 Crash Telemetry & Two-Time-Scale Decomposition
    # ==========================================================================
    ts = pd.to_datetime(cache["ts_aug_ns"], utc=True)
    y_aug = cache["y_1h_aug"]
    sp_lo, sp_hi = cache["split_lo_aug"], cache["split_hi_aug"]
    ou_lo, ou_hi = cache["ours_lo_aug"], cache["ours_hi_aug"]
    u_hi, v_hi = cache["u_hi_aug"], cache["v_hi_aug"]
    eb = cache["eb_aug"]
    st = cache["stress_aug"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0]})
    ax1.fill_between(ts, ou_lo, ou_hi, color=TEAL, alpha=0.22, label="Sig-TS-DPID 90% Band (Ours)")
    ax1.plot(ts, ou_hi, color=TEAL, lw=1.15)
    ax1.plot(ts, sp_hi, color=CRIMSON, lw=1.0, ls="--", alpha=0.85, label="Asym Split CQR Upper Bound (Cov Collapse)")
    ax1.plot(ts, y_aug, color="#111827", lw=0.85, alpha=0.85, label="Realized 1h log-RV")
    # Highlight upper breaches of Split CQR that Ours covers
    saved = (y_aug > sp_hi) & (y_aug <= ou_hi)
    if np.any(saved):
        ax1.scatter(ts[saved], y_aug[saved], color=CRIMSON, s=11, zorder=5, alpha=0.75, label=f"Split CQR Breaches Covered by Ours (n={int(np.sum(saved))})")
    ax1.set_ylabel("1-Hour Forward log-RV")
    ax1.set_title("(a) August 1–6, 2024 Flash Crash: 1-Hour Conformal Interval Adaptation (12-Bar Delayed Feedback)")
    ax1.legend(loc="upper left", fontsize=8.0, ncol=2)

    ax2.plot(ts, u_hi, color=NAVY, lw=1.3, label="Slow Unbiased Integrator $u_t^{slow}$")
    ax2.plot(ts, v_hi, color=AMBER, lw=1.3, label="Decaying Regime Burst $v_t^{fast}$ (Zero Ratchet)")
    ax2.fill_between(ts, 0, st * 0.6, color=SLATE, alpha=0.18, label="Causal BOCPD + $W_1$ Stress (scaled)")
    eb_idx = eb > 0
    if np.any(eb_idx):
        ax2.scatter(ts[eb_idx], v_hi[eb_idx] + 0.03, color=CRIMSON, marker="^", s=22, zorder=6, label=f"Causal Early-Breach Triggers (n={int(np.sum(eb_idx))})")
    ax2.axhline(0.0, color="#374151", lw=0.7, ls=":")
    ax2.set_ylabel("Upper Score Shift")
    ax2.set_title("(b) Two-Time-Scale Decomposition & Zero-Leakage Early-Breach Telemetry")
    ax2.legend(loc="upper left", fontsize=7.9, ncol=2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_aug_crash_dpid_telemetry.png")
    plt.close(fig)

    # ==========================================================================
    # FIG 3: Ratchet Frontier (Aug_Full) + Crash Reliability Diagram (ECE)
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    e2_aug = data["exp2_1h_conformal"]["Aug_Full"]
    plot_models = [
        ("Raw Sig-LGBM QR", SLATE, "s", (-10, 6)),
        ("Asym Split CQR", CRIMSON, "X", (6, -12)),
        ("Delayed Rolling", PURPLE, "^", (6, 4)),
        ("Delayed NexCP", "#2563EB", "D", (-50, -14)),
        ("Naive Delayed ACI", "#B91C1C", "v", (-32, 7)),
        ("Fixed QT (0.15)", NAVY, "o", (-68, -12)),
        ("Fixed QT (0.75)", "#92400E", "P", (-45, 7)),
        ("Single-Int (Ratchet)", AMBER, "h", (-52, 7)),
        ("Sig-TS-DPID (Ours)", TEAL, "*", (-20, -16)),
    ]
    for nm, col, mk, (dx, dy) in plot_models:
        d = e2_aug[nm]
        sz = 190 if nm == "Sig-TS-DPID (Ours)" else 68
        ax1.scatter(d["worst_local_coverage"] * 100.0, d["winkler_score"], color=col, marker=mk, s=sz, zorder=6 if "Ours" in nm else 4, edgecolors="white", lw=0.6)
        short = nm.replace(" (Ours)", "\n(Ours)").replace("Single-Int (Ratchet)", "Single-Int\n(Ratchet, 92.1% Cov)")
        ax1.annotate(short, (d["worst_local_coverage"] * 100.0, d["winkler_score"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.5, fontweight="bold" if "Ours" in nm else "normal", color=col)
    ax1.set_xlabel("Worst-Case 24h Rolling Local Coverage (%)  [Higher Better]")
    ax1.set_ylabel("Mean Winkler Score  [Lower Better]")
    ax1.set_title("(a) Aug 2024 Efficiency–Robustness Frontier (h=12)")
    ax1.set_xlim(47, 86)
    ax1.set_ylim(2.56, 2.84)

    # Panel B: Reliability Diagram on Aug 1-5 Crash
    yc = cache["y_c_crash"]
    cal_curves = [
        ("Raw Sig-LGBM", cache["p_raw_crash"], SLATE, "--", "o"),
        ("Static Platt", cache["p_platt_crash"], CRIMSON, ":", "s"),
        ("Static Isotonic", cache["p_iso_crash"], AMBER, "-.", "^"),
        ("Online RM-Platt (Ours)", cache["p_on_crash"], TEAL, "-", "D"),
    ]
    ax2.plot([0, 1], [0, 1], color="#111827", lw=1.0, ls="--", alpha=0.65, label="Perfect Calibration")
    for lbl, pr, col, ls, mk in cal_curves:
        ec = expected_calibration_error(yc, pr, n_bins=10)
        valid = np.isfinite(ec["bin_conf"]) & (ec["bin_count"] >= 8)
        ax2.plot(ec["bin_conf"][valid], ec["bin_acc"][valid], color=col, ls=ls, marker=mk, ms=4.5, lw=1.6 if "Ours" in lbl else 1.15,
                 label=f"{lbl} (ECE={ec['ece']:.4f})")
    ax2.set_xlabel("Predicted Tail-Volatility Probability")
    ax2.set_ylabel("Empirical Tail Frequency (Aug 1–5 Crash)")
    ax2.set_title("(b) Reliability Under Prior Shift (7.3% → 20.9%)")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ratchet_frontier_and_calibration.png")
    plt.close(fig)

    # ==========================================================================
    # FIG 4: Multi-Horizon 95% Dynamic Conformal VaR Backtest (5m & 1h)
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    v5 = data["exp4_var"]["var_5m"]
    m5_keys = ["EWMA-Normal 5m", "Sig-LGBM Gauss 5m", "Split CQR 5m", "ACI Conformal 5m", "Sig-TS-DPID 5m"]
    m5_lbls = ["EWMA\nNormal", "LGBM\nGauss", "Split\nCQR", "ACI\nConf.", "Sig-TS-DPID\n(Ours)"]
    x5 = np.arange(len(m5_keys))
    w = 0.25
    for idx_s, (sn, col, slbl) in enumerate([("Aug_Full", NAVY, "Aug Full"), ("Aug_Crash_1_5", CRIMSON, "Aug 1–5 Crash"), ("Sep_Stat", TEAL, "Sep Stat")]):
        vals = [v5[sn][k]["viol_pct"] for k in m5_keys]
        bars = ax1.bar(x5 + (idx_s - 1) * w, vals, w, label=slbl, color=col, alpha=0.88)
        for j, b in enumerate(bars):
            pcc = v5[sn][m5_keys[j]]["p_cc"]
            if pcc < 0.05:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, "×", ha="center", va="bottom", color=CRIMSON, fontsize=8.5, fontweight="bold")
    ax1.axhline(5.0, color="#111827", lw=1.2, ls="--", label="Target 5.0% (× = Fail CC)")
    ax1.set_xticks(x5)
    ax1.set_xticklabels(m5_lbls, fontsize=8.3)
    ax1.set_ylabel("Empirical VaR Violation Rate (%)")
    ax1.set_title("(a) 5-Minute 95% VaR: Christoffersen Backtest")
    ax1.set_ylim(0, 10.6)
    ax1.legend(loc="upper right", fontsize=7.6)

    # Panel B: 5m Pinball Loss vs Mean VaR Buffer on Aug_Full & Sep_Stat
    pin_aug = [v5["Aug_Full"][k]["pinball_bps"] for k in m5_keys]
    pin_sep = [v5["Sep_Stat"][k]["pinball_bps"] for k in m5_keys]
    var_aug = [v5["Aug_Full"][k]["mean_var_bps"] for k in m5_keys]
    b_pa = ax2.bar(x5 - 0.18, pin_aug, 0.34, label="Aug Full Pinball (bps)", color=NAVY, alpha=0.90)
    b_ps = ax2.bar(x5 + 0.18, pin_sep, 0.34, label="Sep Stat Pinball (bps)", color=TEAL, alpha=0.90)
    b_pa[-1].set_edgecolor("#F59E0B"); b_pa[-1].set_linewidth(1.8)
    b_ps[-1].set_edgecolor("#F59E0B"); b_ps[-1].set_linewidth(1.8)
    for i, (pa, ps, va) in enumerate(zip(pin_aug, pin_sep, var_aug)):
        ax2.text(i - 0.18, pa + 0.025, f"{pa:.3f}", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold" if i == 4 else "normal")
        ax2.text(i + 0.18, ps + 0.025, f"{ps:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEAL, fontweight="bold" if i == 4 else "normal")
    ax2.set_xticks(x5)
    ax2.set_xticklabels(m5_lbls, fontsize=8.3)
    ax2.set_ylabel("95% Pinball Loss (bps)  [Lower Better]")
    ax2.set_title("(b) 5-Minute 95% VaR Pinball Efficiency")
    ax2.set_ylim(1.45, 2.72)
    ax2.legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_dynamic_var_backtest.png")
    plt.close(fig)

    # ==========================================================================
    # EXPORT LOCKED LATEX TABLES (tables_paper3.tex)
    # ==========================================================================
    tex = [
        "% Auto-generated locked LaTeX tables from paper3_final.json",
        "% Table 1: Path Signatures + asinh Stabilization",
        "\\begin{table}[h]\\centering\\small",
        "\\begin{tabular}{lcccc}\\hline",
        "Model & 5m RMSE & 5m Crash RMSE & 1h RMSE & 1h Crash RMSE \\\\ \\hline",
    ]
    for k in keys:
        tex.append(f"{k} & {e1_5m[k]['rmse_oos']:.4f} & {e1_5m[k]['rmse_crash']:.4f} & {e1_1h[k]['rmse_oos']:.4f} & {e1_1h[k]['rmse_crash']:.4f} \\\\")
    tex += ["\\hline\\end{tabular}\\end{table}\n"]
    (RES_DIR / "tables_paper3.tex").write_text("\n".join(tex), encoding="utf-8")

    # Audit generated PNGs
    lines = ["=== PAPER 3 FIGURES & TABLES GENERATED ==="]
    for fn in sorted(FIG_DIR.glob("*.png")):
        im = plt.imread(fn)
        lines.append(f"  {fn.name:42s} | {fn.stat().st_size/1024:6.1f} KB | {im.shape[1]}x{im.shape[0]} px")
    lines.append(f"  tables_paper3.tex                          | {(RES_DIR/'tables_paper3.tex').stat().st_size/1024:6.1f} KB")
    rep = "\n".join(lines)
    print(rep)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[Console]::InputEncoding=[Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
        input=rep.encode("utf-8"), check=True,
    )
    print("\n>>> FIGURE AUDIT COPIED — Press Ctrl+V <<<")


if __name__ == "__main__":
    main()
