import numpy as np
import pytest
from qmlab.econometrics.drift_watch.detector import StreamingDriftDetector
from qmlab.econometrics.drift_watch.models import DriftMonitorConfig
from qmlab.econometrics.drift_watch.wasserstein import WassersteinKernel


def test_wasserstein_exact_mean_shift():
    rng = np.random.default_rng(42)
    u = np.sort(rng.normal(loc=0.0, scale=1.0, size=200))
    shift_c = 2.5
    v = u + shift_c

    w1 = WassersteinKernel.distance_equal_length_sorted(u, v)
    assert pytest.approx(w1, abs=1e-6) == shift_c


def test_detector_identifies_mean_drift():
    rng = np.random.default_rng(123)
    cfg = DriftMonitorConfig(
        reference_window_size=300,
        test_window_size=100,
        alert_threshold_multiplier=2.5,
    )
    detector = StreamingDriftDetector(cfg)

    baseline = rng.normal(loc=0.0, scale=0.5, size=300)
    detector.set_reference_data(baseline)

    calm_ticks = rng.normal(loc=0.0, scale=0.5, size=100)
    res_calm = None
    for x in calm_ticks:
        res_calm = detector.update(float(x))

    assert res_calm is not None
    assert res_calm.is_drift_detected is False
    assert res_calm.wasserstein_distance < res_calm.threshold

    shocked_ticks = rng.normal(loc=1.8, scale=0.5, size=100)
    drift_detected = False
    for x in shocked_ticks:
        res = detector.update(float(x))
        if res is not None and res.is_drift_detected:
            drift_detected = True
            break

    assert drift_detected is True


def test_detector_identifies_variance_explosion_drift():
    rng = np.random.default_rng(999)
    cfg = DriftMonitorConfig(
        reference_window_size=400,
        test_window_size=150,
        alert_threshold_multiplier=2.0,
    )
    detector = StreamingDriftDetector(cfg)

    baseline = rng.normal(loc=0.0, scale=0.1, size=400)
    detector.set_reference_data(baseline)

    turbulent_ticks = rng.normal(loc=0.0, scale=1.0, size=150)
    drift_detected = False
    for x in turbulent_ticks:
        res = detector.update(float(x))
        if res is not None and res.is_drift_detected:
            drift_detected = True
            break

    assert drift_detected is True
