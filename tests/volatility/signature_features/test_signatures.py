import numpy as np
from qmlab.volatility.signature_features import chen_multiply, compute_path_signature, extract_bar_signatures, levy_areas_from_sig2

def test_chen_identity_depth3():
    rng = np.random.default_rng(42)
    paths = np.cumsum(rng.normal(0.0, 0.2, size=(5, 40, 4)), axis=1)
    sig_full = compute_path_signature(paths, depth=3)
    sig_chen = chen_multiply(compute_path_signature(paths[:, :18, :], depth=3), compute_path_signature(paths[:, 17:, :], depth=3))
    for k in (1, 2, 3):
        np.testing.assert_allclose(sig_full[k], sig_chen[k], atol=1e-10, rtol=1e-10)

def test_time_reparam_and_levy_area():
    t = np.linspace(0.0, 1.0, 80)
    p1 = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), t], axis=-1)
    p2 = np.stack([np.sin(2 * np.pi * t**2), np.cos(2 * np.pi * t**2), t**2], axis=-1)
    s1, s2 = compute_path_signature(p1, depth=2), compute_path_signature(p2, depth=2)
    np.testing.assert_allclose(s1[1], s2[1], atol=1e-12)
    np.testing.assert_allclose(s1[2], s2[2], atol=2e-2)
    assert abs(levy_areas_from_sig2(s1[2])[0] - (-np.pi)) < 0.02

def test_extract_bar_signatures():
    rng = np.random.default_rng(7)
    close = 3000.0 * np.exp(np.cumsum(rng.normal(0.0, 2e-4, size=(12, 300)), axis=1))
    qvol = rng.exponential(1500.0, size=(12, 300))
    feats, names = extract_bar_signatures(close, qvol, depth=3, subsample=5, include_depth3_diag=True)
    assert feats.shape == (12, 36) and len(names) == 36 and np.all(np.isfinite(feats))
