import numpy as np
from qmlab.dro.conformal_timeseries import ACIConformal, NexCPConformal, RACIConformal, RollingCQR, SplitCQR, interval_metrics

def test_raci_recovers_coverage_under_shock():
    rng = np.random.default_rng(123)
    y_cal = rng.normal(0.0, 1.0, 400)
    lo_c, hi_c = np.full(400, -1.2), np.full(400, 1.2)
    y_t = np.concatenate([rng.normal(0.0, 1.0, 300), rng.normal(0.0, 4.0, 300)])
    lo_t, hi_t = np.full(600, -1.2), np.full(600, 1.2)
    cp, w1 = np.zeros(600), np.zeros(600)
    cp[300:305] = 0.9; w1[300:] = 6.0

    s_lo, s_hi = SplitCQR(0.10).fit(y_cal, lo_c, hi_c).predict(lo_t, hi_t)
    r_lo, r_hi, diag = RACIConformal().run_online(y_cal, lo_c, hi_c, y_t, lo_t, hi_t, cp, w1)
    ms = interval_metrics(y_t[300:], s_lo[300:], s_hi[300:], 0.10, 50)
    mr = interval_metrics(y_t[300:], r_lo[300:], r_hi[300:], 0.10, 50)
    assert ms["marginal_coverage"] < 0.60 and mr["marginal_coverage"] > 0.82
    assert mr["winkler_score"] < ms["winkler_score"]
    assert float(np.max(diag["gamma_t"])) > float(np.min(diag["gamma_t"]))

def test_baselines():
    rng = np.random.default_rng(5)
    yc, yt = rng.normal(0, 1, 200), rng.normal(0, 1, 200)
    lc, hc, lt, ht = np.full(200, -1.0), np.full(200, 1.0), np.full(200, -1.0), np.full(200, 1.0)
    for lo, hi in [
        RollingCQR(0.10, 100).run_online(yc, lc, hc, yt, lt, ht),
        ACIConformal(0.10, 0.01, 100).run_online(yc, lc, hc, yt, lt, ht)[:2],
        NexCPConformal(0.10, 0.99, 100).run_online(yc, lc, hc, yt, lt, ht),
    ]:
        assert np.all(hi >= lo) and 0.80 <= interval_metrics(yt, lo, hi, 0.10, 50)["marginal_coverage"] <= 0.98


def test_two_time_scale_dpid_zero_ratchet_and_early_breach():
    from qmlab.dro.conformal_timeseries import TSDPIDConfig, TwoTimeScaleDPID
    rng = np.random.default_rng(77)
    n = 2000
    rv = np.exp(rng.normal(-10.0, 0.5, size=n))
    rv[800:1000] *= 25.0  # sharp volatility regime burst
    cs = np.cumsum(np.insert(rv, 0, 0.0))
    H = 12
    y = np.log((cs[H + 1 :] - cs[1:-H]) / H)
    m = len(y)
    lo, hi = np.full(m, -11.0), np.full(m, -9.0)
    stress = np.zeros(m)
    stress[800:1000] = 0.9
    cfg = TSDPIDConfig(alpha=0.10, delay=H, eta_calm=0.20, eta_burst=0.90, lam_decay=0.96, early_breach=True)
    ol, oh, diag = TwoTimeScaleDPID(cfg).run_asymmetric_interval(y, lo, hi, 0.0, 0.0, stress, rv_step=rv[:m])
    assert float(np.sum(diag["early_breaches"])) > 0
    # After burst ends, v_hi decays back toward 0 -> no persistent ratchet over-coverage
    assert abs(float(np.mean(diag["v_hi"][1500:]))) < 0.05
    cov_tail = float(np.mean((y[1200:] >= ol[1200:]) & (y[1200:] <= oh[1200:])))
    assert 0.85 <= cov_tail <= 0.95
