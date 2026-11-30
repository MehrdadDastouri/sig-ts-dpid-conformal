import numpy as np
import pytest
from qmlab.econometrics.regime_shift.detector import BOCPDDetector
from qmlab.econometrics.regime_shift.models import NIGPrior


def test_stationary_series_monotonically_increases_run_length():
    rng = np.random.default_rng(42)
    stationary_data = rng.normal(loc=0.0, scale=1.0, size=50)

    detector = BOCPDDetector(hazard_rate=200.0, max_run_length=100)
    states = [detector.update(float(x)) for x in stationary_data]

    final_state = states[-1]
    assert final_state.max_aposteriori_run_length > 35
    assert final_state.changepoint_probability < 0.20


def test_sudden_mean_shift_detection():
    rng = np.random.default_rng(123)
    r1 = rng.normal(loc=0.0, scale=0.5, size=80)
    r2 = rng.normal(loc=5.0, scale=0.5, size=50)
    data = np.concatenate([r1, r2])

    detector = BOCPDDetector(hazard_rate=100.0, cp_threshold=0.4)

    cp_detected_steps = []
    run_lengths_after_jump = []
    for idx, x in enumerate(data):
        state = detector.update(float(x))
        if state.is_changepoint:
            cp_detected_steps.append(idx + 1)
        if 80 <= idx <= 83:
            run_lengths_after_jump.append(state.max_aposteriori_run_length)

    assert any(80 <= step <= 84 for step in cp_detected_steps)
    assert min(run_lengths_after_jump) <= 3


def test_volatility_explosion_detection():
    rng = np.random.default_rng(999)
    quiet = rng.normal(loc=0.0, scale=0.1, size=70)
    turbulent = rng.normal(loc=0.0, scale=2.5, size=40)
    data = np.concatenate([quiet, turbulent])

    detector = BOCPDDetector(
        hazard_rate=80.0,
        prior=NIGPrior(mu=0.0, kappa=1.0, alpha=2.0, beta=0.02),
        cp_threshold=0.35,
    )

    detected = False
    for idx, x in enumerate(data):
        st = detector.update(float(x))
        if idx >= 70 and st.is_changepoint:
            detected = True
            break

    assert detected is True
