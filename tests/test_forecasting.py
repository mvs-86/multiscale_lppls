"""Tests for forecasting/lasso_forecast.py."""

import numpy as np
import pandas as pd
import pytest
from forecasting.lasso_forecast import (
    fit_ar1,
    ar1_iterate_forecast,
    fit_lasso_model,
    lasso_predict,
    lasso_iterate_forecast,
    block_mean_correction,
    clark_west_test,
    expanding_window_forecast,
)


def make_ar1_series(n=200, a0=0.001, a1=0.3, sigma=0.02, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = a0 + a1 * y[t - 1] + rng.normal(0, sigma)
    return y


def test_fit_ar1_recovers_params():
    y = make_ar1_series(n=2000, a0=0.001, a1=0.5)
    a0_hat, a1_hat = fit_ar1(y)
    assert abs(a0_hat - 0.001) < 0.01
    assert abs(a1_hat - 0.5) < 0.05


def test_ar1_forecast_shape():
    preds = ar1_iterate_forecast(y_last=0.0, a0=0.001, a1=0.3, h=4)
    assert len(preds) == 4


def test_ar1_forecast_collapses_to_fixed_point():
    # AR(1) with a1=0 -> forecasts all equal a0
    preds = ar1_iterate_forecast(y_last=5.0, a0=0.002, a1=0.0, h=5)
    assert np.allclose(preds, 0.002)


def test_block_mean_correction_h1():
    # h=1: block mean = mean(residuals)
    resid = np.array([0.1, -0.2, 0.3, -0.4])
    assert abs(block_mean_correction(resid, h=1) - np.mean(resid)) < 1e-10


def test_block_mean_correction_h2():
    resid = np.array([0.1, 0.3, -0.2, 0.4])
    # blocks: [0.1, 0.3] -> mean 0.2; [-0.2, 0.4] -> mean 0.1; grand mean = 0.15
    result = block_mean_correction(resid, h=2)
    assert abs(result - 0.15) < 1e-10


def test_fit_lasso_model_shape():
    rng = np.random.default_rng(0)
    y = make_ar1_series(n=150)
    X = rng.normal(0, 0.1, size=(150, 6))  # 6 dummy predictors
    coeffs, alpha = fit_lasso_model(y, X, cv_folds=3)
    assert len(coeffs) == 2 + 6  # a0, a1, 6 betas
    assert alpha > 0


def test_lasso_predict_length():
    rng = np.random.default_rng(1)
    y = make_ar1_series(n=100)
    X = rng.normal(0, 0.1, size=(100, 4))
    coeffs, _ = fit_lasso_model(y, X, cv_folds=3)
    fitted = lasso_predict(y, X, coeffs)
    assert len(fitted) == 99  # T-1


def test_lasso_iterate_forecast_shape():
    coeffs = np.array([0.001, 0.3, 0.01, -0.02, 0.0])
    X_last = np.array([0.5, 0.3, 0.1])
    preds = lasso_iterate_forecast(y_last=0.0, X_last=X_last, coeffs=coeffs, h=4)
    assert len(preds) == 4


def test_clark_west_test_returns_valid():
    rng = np.random.default_rng(0)
    n = 100
    actual = rng.normal(0, 1, n)
    f1 = rng.normal(0, 1.5, n)     # worse model
    f2 = actual + rng.normal(0, 0.1, n)  # nearly perfect model
    stat, pval = clark_west_test(actual, f1, f2)
    assert np.isfinite(stat)
    assert 0 <= pval <= 1


def test_clark_west_pval_low_when_model2_much_better():
    rng = np.random.default_rng(42)
    n = 200
    actual = rng.normal(0, 1, n)
    f1 = rng.normal(0, 2, n)               # poor AR(1)
    f2 = actual + rng.normal(0, 0.01, n)   # near-perfect LASSO
    stat, pval = clark_west_test(actual, f1, f2)
    assert pval < 0.05  # should strongly reject H0


def test_clark_west_pval_near_half_when_models_identical():
    """When f2 == f1, the CW adjustment term is 0 and f_hat = e1^2 - e2^2 = 0."""
    rng = np.random.default_rng(0)
    n = 200
    actual = rng.normal(0, 1, n)
    f1 = rng.normal(0, 2, n)
    f2 = f1.copy()  # identical forecasts -> f_hat = 0 for all t -> mean_f_hat = 0 -> t_stat = 0 -> p = 0.5
    stat, pval = clark_west_test(actual, f1, f2)
    assert abs(stat) < 1e-8
    assert abs(pval - 0.5) < 0.01


def test_expanding_window_ar1_only():
    y = make_ar1_series(n=150)
    results = expanding_window_forecast(y, X=None, h=4, min_train=80)
    assert "actual" in results.columns
    assert "ar1_forecast" in results.columns
    assert len(results) > 0


def test_expanding_window_with_predictors():
    rng = np.random.default_rng(0)
    y = make_ar1_series(n=150)
    X = rng.normal(0, 0.1, size=(150, 6))
    results = expanding_window_forecast(y, X, h=4, min_train=80, cv_folds=3)
    assert "lasso_forecast" in results.columns
    assert len(results) > 0
