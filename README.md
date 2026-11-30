# Sig-TS-DPID: Delay-Compensated Conformal Risk Control Under Non-Stationary Microstructure Regimes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24700165.svg)](https://doi.org/10.5281/zenodo.24700165)

**Working Paper (2026, 14 Pages):** Download PDF *(manuscript available upon academic request)*  
**Author:** Mehrdad Dastouri ([Website](https://mehrdaddastouri.github.io/) · [ORCID](https://orcid.org/0009-0003-7959-770X) · [SSRN Author Page](https://papers.ssrn.com/sol3/cf_dev/AbsByAuth.cfm?per_id=14097988))

---

## Overview

`Sig-TS-DPID` is a strictly causal statistical machine learning and uncertainty quantification framework for multi-horizon volatility intervals, tail-event probabilities, and dynamic Value-at-Risk (VaR) under heavy tails, delayed feedback, and abrupt regime shifts:

1. **`asinh`-Stabilized Depth-3 Path Signatures:** Compresses iterated path integrals to eliminate polynomial blow-up during flash crashes while retaining nonlinear order-flow geometry (Levy areas).
2. **Two-Time-Scale Delay-Compensated Score-Space Conformal PID (`TS-DPID`):** Proves that single-integrator regime-modulated controllers suffer from *equilibrium ratchet bias*; decouples score tracking into a constant-gain slow integrator plus an exponentially decaying regime-gated burst channel with an $\mathcal{O}(H / (\eta_{\text{calm}} T))$ distribution-free long-run coverage guarantee.
3. **Causal Early Upper-Breach Detection & Online Prior-Shift Recalibration:** Exploits monotonicity of cumulative realized variance for early upper-bound breach signaling and applies online regime-modulated logit recalibration under severe prior shift.

---

## Locked Empirical Highlights (Binance 1s ETH/USDC, 15.81M Obs -> 52,703 5m Bars)

| Experiment / Task | Key Metric | Baseline | `Sig-TS-DPID` (Ours) | Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 1:** 5m Flash-Crash Linear Forecast | Crash RMSE | `1.625` (Raw Sig) | **`0.596`** | Eliminates polynomial blow-up; beats HAR-Micro (`DM = -4.68`, `p = 2.9e-6`) |
| **Exp 1:** 1h Volatility Forecast (LightGBM) | OOS RMSE | `0.5919` (HAR-Micro) | **`0.5900`** | Significant gain (`DM = -2.48`, `p = 0.013`) |
| **Exp 2:** 1h 90% Vol Intervals (Aug, 12-bar delay) | Winkler / Worst 24h Cov | `2.763` / `50.7%` (Raw QR) | **`2.601` / `77.1%`** | Lowest Winkler across 9 competitors; removes `92.35%` Sep ratchet bias (`90.33%`) |
| **Exp 3:** Aug Crash Prior-Shift Calibration | Crash ECE | `0.0354` (Raw LGBM) | **`0.0195`** | **`-44.9%`** ECE reduction when tail frequency triples (`7.3% -> 20.9%`) |
| **Exp 4A:** 5m 95% Dynamic Conformal VaR | Aug / Sep Pinball & CC | `2.520` bps (`p_CC=0.000`) | **`2.350` / `1.717` bps** | Only method passing Christoffersen CC across all OOS regimes (`p_CC=0.219`) |

<p align="center">
  <img src="./figures/fig3_ratchet_frontier_and_calibration.png" alt="Ratchet Frontier and Online Calibration" width="95%" />
</p>

---

## Repository Structure

```text
sig-ts-dpid-conformal/
├── paper/           # 14-page working paper PDF
├── src/qmlab/       # Conformal TS-DPID, asinh Path Signatures, BOCPD, W1 shift, CPCV, calibration & stat tests
├── tests/           # Unit tests & causal leakage perturbation guards
├── experiments/     # Dataset builder, benchmarks, final runner, figure/table generator
├── figures/         # 4x 300-DPI publication figures
└── results/         # Locked JSON/LaTeX benchmark outputs
```

## Quickstart & Verification

```bash
pip install -e . pytest
pytest -v
```

## Citation

```bibtex
@misc{dastouri2026conformal,
  title  = {Delay-Compensated Conformal Risk Control Under Non-Stationary Microstructure Regimes: Stabilized Path Signatures, Two-Time-Scale Score Tracking, and Online Recalibration},
  author = {Dastouri, Mehrdad},
  year   = {2026},
  note   = {Working Paper, Preprint},
  url    = {[https://github.com/MehrdadDastouri/sig-ts-dpid-conformal](https://github.com/MehrdadDastouri/sig-ts-dpid-conformal)}
}
```
