"""Tests for lppls/confidence_indicator.py."""

import numpy as np
import pytest
from lppls.confidence_indicator import (
    _compute_ci_for_t2,
    compute_ci_country,
    build_predictor_matrix,
    SCALES,
    N_WINDOWS,
)
from lppls.model import generate_lppls_series


def make_lppls_series(n=500, tc_offset=50, noise=0.02, seed=0):
    """Create a synthetic log P/D ratio series with a known LPPLS bubble."""
    t = np.arange(1, n + 1, dtype=float)
    tc = float(n) + tc_offset
    y = generate_lppls_series(
        tc=tc, m=0.5, omega=6.0, A=5.0, B=-0.3, C1=0.05, C2=-0.03,
        t=t, noise_std=noise, seed=seed
    )
    return y


def test_scales_window_counts():
    for scale, (dt_min, dt_max) in SCALES.items():
        expected = (dt_max - dt_min) // 2
        assert N_WINDOWS[scale] == expected


def test_ci_values_in_range():
    y = make_lppls_series(n=400)
    # Use short scale, t2 near end
    t2 = 350
    ci_pos, ci_neg = _compute_ci_for_t2(y, t2, scale="short")
    assert 0.0 <= ci_pos <= 1.0
    assert 0.0 <= ci_neg <= 1.0


def test_ci_pos_and_neg_are_independent():
    """ci_pos + ci_neg need not equal 1 (unqualified fits count in denominator)."""
    y = make_lppls_series(n=400)
    t2 = 350
    ci_pos, ci_neg = _compute_ci_for_t2(y, t2, scale="short")
    assert ci_pos + ci_neg <= 1.0 + 1e-9


def test_compute_ci_country_output_shape():
    y = make_lppls_series(n=400)
    df = compute_ci_country(y, scale="short", t2_step=5, n_jobs=1)
    assert "ci_positive" in df.columns
    assert "ci_negative" in df.columns
    assert len(df) > 0
    assert (df["ci_positive"] >= 0).all()
    assert (df["ci_positive"] <= 1).all()
    assert (df["ci_negative"] >= 0).all()
    assert (df["ci_negative"] <= 1).all()


def test_build_predictor_matrix_columns():
    y = make_lppls_series(n=400)
    from lppls.confidence_indicator import compute_all_indicators
    result = compute_all_indicators({"USA": y}, t2_step=10, n_jobs=1)
    X = build_predictor_matrix(result)
    expected_cols = [
        "USA_ci_short_pos", "USA_ci_short_neg",
        "USA_ci_medium_pos", "USA_ci_medium_neg",
        "USA_ci_long_pos", "USA_ci_long_neg",
    ]
    for col in expected_cols:
        assert col in X.columns, f"Missing column: {col}"
