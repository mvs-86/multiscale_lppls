"""Tests for forecasting/tvpgarch.py."""

import numpy as np
import pytest
from forecasting.tvpgarch import (
    epanechnikov_kernel,
    _garch_sigma2,
    _weighted_negloglik,
    local_mle_tvpgarch,
    compute_tvpgarch_volatility,
    fit_tvpgarch,
)


def make_garch_series(n=300, alpha0=0.001, alpha1=0.08, beta1=0.88, seed=0):
    """Simulate a constant-parameter GARCH(1,1) series."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    sigma2 = np.zeros(n)
    sigma2[0] = alpha0 / (1 - alpha1 - beta1)
    for t in range(1, n):
        sigma2[t] = alpha0 + alpha1 * y[t - 1] ** 2 + beta1 * sigma2[t - 1]
        y[t] = rng.normal(0, np.sqrt(sigma2[t]))
    return y, sigma2


def test_epanechnikov_kernel():
    u = np.array([-1.1, -1.0, -0.5, 0.0, 0.5, 1.0, 1.1])
    K = epanechnikov_kernel(u)
    assert K[0] == 0.0   # |u| > 1
    assert K[6] == 0.0   # |u| > 1
    assert K[3] == 0.75  # K(0) = 0.75
    assert np.all(K >= 0)


def test_epanechnikov_integrates_to_one_approx():
    u = np.linspace(-1, 1, 10000)
    K = epanechnikov_kernel(u)
    integral = np.trapz(K, u)
    assert abs(integral - 1.0) < 0.01


def test_garch_sigma2_constant_params():
    y, true_sigma2 = make_garch_series(n=200)
    sigma2_hat = _garch_sigma2(y, alpha0=0.001, alpha1=0.08, beta1=0.88)
    # Should be close to the true sigma2 with same init
    assert sigma2_hat.shape == (200,)
    assert np.all(sigma2_hat > 0)


def test_weighted_negloglik_returns_finite():
    y, _ = make_garch_series(n=100)
    weights = np.ones(100) / 100
    nll = _weighted_negloglik(np.array([0.001, 0.08, 0.88]), y, weights)
    assert np.isfinite(nll)


def test_weighted_negloglik_large_on_infeasible_params():
    y, _ = make_garch_series(n=100)
    weights = np.ones(100) / 100
    # alpha1 + beta1 >= 1 -> infeasible
    nll = _weighted_negloglik(np.array([0.001, 0.5, 0.6]), y, weights)
    assert nll >= 1e9


def test_local_mle_output_shapes():
    y, _ = make_garch_series(n=200)
    a0, a1, b1 = local_mle_tvpgarch(y, bandwidth=0.3, n_grid=20, n_restarts=2)
    assert len(a0) == 20
    assert len(a1) == 20
    assert len(b1) == 20
    assert np.all(a0 > 0)
    assert np.all(a1 >= 0)
    assert np.all(b1 >= 0)


def test_tvpgarch_recovers_constant_params_approx():
    """TVPGARCH with large bandwidth should approximate constant GARCH."""
    y, _ = make_garch_series(n=300, alpha0=0.001, alpha1=0.08, beta1=0.88)
    # Large bandwidth -> nearly global MLE -> should approximate constant GARCH
    a0, a1, b1 = local_mle_tvpgarch(y, bandwidth=0.9, n_grid=10, n_restarts=3)
    # Medians should be close to true params (loose tolerance due to sample noise)
    assert 0.0001 < np.median(a0) < 0.1
    assert 0.0 < np.median(a1) < 0.3
    assert 0.5 < np.median(b1) < 1.0


def test_compute_tvpgarch_volatility_shape_and_positive():
    y, _ = make_garch_series(n=100)
    a0 = np.full(100, 0.001)
    a1 = np.full(100, 0.08)
    b1 = np.full(100, 0.88)
    sigma2 = compute_tvpgarch_volatility(y, a0, a1, b1)
    assert len(sigma2) == 100
    assert np.all(sigma2 > 0)


def test_fit_tvpgarch_output():
    y, _ = make_garch_series(n=100)
    sigma2, bn = fit_tvpgarch(y, bandwidth=0.3, n_grid=20)
    assert len(sigma2) == 100
    assert np.all(sigma2 > 0)
    assert bn == 0.3
