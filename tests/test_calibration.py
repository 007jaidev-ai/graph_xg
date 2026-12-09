"""Calibration preserves ranking (monotonic) and outputs valid probabilities."""
import numpy as np

from graphxg.models.baselines import calibrate


def test_calibration_in_range_and_monotonic():
    rng = np.random.default_rng(0)
    p_val = rng.uniform(0, 1, 400)
    y_val = (rng.uniform(0, 1, 400) < p_val).astype(int)  # roughly-calibrated labels
    p_test = np.linspace(0.01, 0.99, 60)

    name, p_cal = calibrate(p_val, y_val, p_test)

    assert name in ("platt", "isotonic")
    assert p_cal.min() >= 0.0 and p_cal.max() <= 1.0
    # Monotonic in the raw prob => ranking (AUC) is preserved.
    order = np.argsort(p_test)
    assert np.all(np.diff(p_cal[order]) >= -1e-9)
