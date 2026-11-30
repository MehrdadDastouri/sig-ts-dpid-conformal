import numpy as np
from qmlab.validation.calibration import IsotonicCalibrator, PlattCalibrator, brier_score, brier_skill_score, expected_calibration_error
from qmlab.validation.cpcv_validator import CombinatorialPurgedCV
from qmlab.validation.stat_tests import check_causal_leakage, christoffersen_test, diebold_mariano_test, kupiec_pof_test

def test_cpcv_no_overlap():
    cv = CombinatorialPurgedCV(6, 2, 10, 15)
    splits = list(cv.split(600))
    assert cv.get_n_splits() == 15 and len(splits) == 15
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0

def test_calibration_reduces_ece():
    rng = np.random.default_rng(9)
    z = rng.normal(0.0, 1.5, 2000)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-z)))
    p_raw = 1.0 / (1.0 + np.exp(-3.0 * z))
    pl = PlattCalibrator().fit(p_raw[:1000], y[:1000]).predict(p_raw[1000:])
    iso = IsotonicCalibrator().fit(p_raw[:1000], y[:1000]).predict(p_raw[1000:])
    ece_raw = expected_calibration_error(y[1000:], p_raw[1000:])["ece"]
    assert expected_calibration_error(y[1000:], pl)["ece"] < ece_raw
    assert expected_calibration_error(y[1000:], iso)["ece"] < ece_raw
    assert brier_score(y[1000:], pl) < brier_score(y[1000:], p_raw[1000:]) and brier_skill_score(y[1000:], pl) > 0.1

def test_stat_tests_and_leakage():
    rng = np.random.default_rng(11)
    dm = diebold_mariano_test(rng.normal(1.0, 0.2, 500), rng.normal(1.3, 0.2, 500), h=1)
    assert dm["dm_stat"] < -10.0 and dm["p_value"] < 1e-6
    v_bad = np.zeros(2000, int); v_bad[500:650] = 1
    assert kupiec_pof_test(rng.binomial(1, 0.05, 2000), 0.05)["p_value"] > 0.01
    assert christoffersen_test(v_bad, 0.05)["p_cc"] < 1e-6
    raw = rng.normal(0.0, 1.0, 200)
    assert check_causal_leakage(lambda x: np.cumsum(x), raw, 100)["passed"] is True
    assert check_causal_leakage(lambda x: x - np.mean(x), raw, 100)["passed"] is False


def test_online_logit_prior_shift():
    from qmlab.validation.calibration import OnlineLogitCalibrator
    rng = np.random.default_rng(19)
    z = rng.normal(-2.0, 1.0, 2000)
    # Prior shift in second half (+1.5 logit shift)
    shift = np.where(np.arange(2000) >= 1000, 1.5, 0.0)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(z + shift))))
    p_raw = 1.0 / (1.0 + np.exp(-z))
    stress = np.where(np.arange(2000) >= 1000, 0.8, 0.0)
    p_on = OnlineLogitCalibrator().run_online(p_raw, y, stress)
    assert expected_calibration_error(y[1200:], p_on[1200:])["ece"] < expected_calibration_error(y[1200:], p_raw[1200:])["ece"]
