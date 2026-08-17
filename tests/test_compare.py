import numpy as np
import pytest

from market.compare import blend_probs, fit_blend_weight
from model.calibrate import brier, calibration_table, fit_isotonic, log_loss


def test_blend_basic():
    out = blend_probs(np.array([0.6]), np.array([0.7]), w=0.8)
    assert out[0] == pytest.approx(0.8 * 0.7 + 0.2 * 0.6)


def test_blend_falls_back_to_model_when_market_missing():
    out = blend_probs(np.array([0.6, 0.55]), np.array([np.nan, 0.5]), w=0.9)
    assert out[0] == pytest.approx(0.6)
    assert out[1] == pytest.approx(0.9 * 0.5 + 0.1 * 0.55)


def test_fit_blend_weight_prefers_better_source():
    rng = np.random.default_rng(0)
    n = 3000
    p_true = rng.uniform(0.2, 0.8, n)
    y = (rng.random(n) < p_true).astype(float)
    p_market = np.clip(p_true + rng.normal(0, 0.02, n), 0.01, 0.99)  # sharp
    p_model = np.clip(p_true + rng.normal(0, 0.10, n), 0.01, 0.99)   # noisy
    seasons = np.repeat([2022, 2023, 2024], n // 3)
    res = fit_blend_weight(p_model, p_market, y, seasons)
    assert res["best_w"] >= 0.7  # market should dominate
    assert res["log_loss_at_best"] <= res["log_loss_model_only"]


def test_fit_blend_weight_requires_three_seasons():
    n = 200
    with pytest.raises(ValueError, match="3 seasons"):
        fit_blend_weight(
            np.full(n, 0.5), np.full(n, 0.5), np.ones(n), np.repeat([2024], n)
        )


def test_log_loss_and_brier_sanity():
    y = np.array([1.0, 0.0])
    good = np.array([0.9, 0.1])
    bad = np.array([0.5, 0.5])
    assert log_loss(good, y) < log_loss(bad, y)
    assert brier(good, y) < brier(bad, y)


def test_isotonic_fixes_systematic_bias():
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.1, 0.9, 5000)
    y = (rng.random(5000) < p_true).astype(float)
    p_overconfident = np.clip(0.5 + (p_true - 0.5) * 1.6, 0.01, 0.99)
    iso = fit_isotonic(p_overconfident, y)
    fixed = iso.predict(p_overconfident)
    assert log_loss(fixed, y) < log_loss(p_overconfident, y)


def test_calibration_table_shape():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 1000)
    y = (rng.random(1000) < p).astype(float)
    tab = calibration_table(p, y, bins=10)
    assert tab["n"].sum() == 1000
    assert tab["gap"].abs().max() < 0.15
