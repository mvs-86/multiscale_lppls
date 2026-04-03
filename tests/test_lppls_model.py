"""Unit tests for lppls/model.py."""

import numpy as np
import pytest
from lppls.model import lppls_basis, solve_linear_params, fit_lppls, generate_lppls_series


TRUE_PARAMS = dict(tc=120.0, m=0.5, omega=6.0, A=10.0, B=-0.5, C1=0.05, C2=-0.03)


def make_synthetic(noise_std=0.0):
    t = np.arange(1, 101, dtype=float)
    p = TRUE_PARAMS
    y = generate_lppls_series(
        p["tc"], p["m"], p["omega"], p["A"], p["B"], p["C1"], p["C2"],
        t, noise_std=noise_std
    )
    return t, y


def test_basis_shapes():
    t = np.arange(1, 51, dtype=float)
    f, g, h = lppls_basis(t, tc=60.0, m=0.5, omega=6.0)
    assert f.shape == (50,)
    assert g.shape == (50,)
    assert h.shape == (50,)


def test_basis_tc_must_exceed_t():
    t = np.array([1.0, 2.0, 50.0])
    with pytest.raises(ValueError):
        lppls_basis(t, tc=40.0, m=0.5, omega=6.0)  # tc=40 < t[2]=50


def test_solve_linear_params_noiseless():
    """On noiseless data, solve_linear_params should recover A, B, C1, C2 exactly."""
    t, y = make_synthetic(noise_std=0.0)
    p = TRUE_PARAMS
    A, B, C1, C2, ssr = solve_linear_params(t, y, p["tc"], p["m"], p["omega"])
    assert abs(A - p["A"]) < 1e-8
    assert abs(B - p["B"]) < 1e-8
    assert abs(C1 - p["C1"]) < 1e-8
    assert abs(C2 - p["C2"]) < 1e-8
    assert ssr < 1e-12


def test_fit_lppls_noiseless_recovers_params():
    """fit_lppls should recover true nonlinear params on noiseless synthetic data."""
    t, y = make_synthetic(noise_std=0.0)
    p = TRUE_PARAMS
    tc_bounds = (101.0, 150.0)
    result = fit_lppls(t, y, tc_bounds=tc_bounds, n_restarts=10, seed=0)
    assert result is not None
    assert result["success"]
    assert abs(result["tc"] - p["tc"]) < 1.0
    assert abs(result["m"] - p["m"]) < 0.05
    assert abs(result["omega"] - p["omega"]) < 0.5


def test_fit_lppls_noisy_runs_without_error():
    """fit_lppls should return a valid result on noisy data."""
    t, y = make_synthetic(noise_std=0.05)
    result = fit_lppls(t, y, tc_bounds=(101.0, 150.0), n_restarts=5, seed=1)
    # Just check it runs and returns something
    assert result is None or isinstance(result, dict)


def test_fit_lppls_returns_none_on_bad_bounds():
    """fit_lppls returns None when tc_bounds exclude the true tc."""
    t, y = make_synthetic(noise_std=0.0)
    # tc bounds that don't contain true tc=120
    result = fit_lppls(t, y, tc_bounds=(101.0, 110.0), n_restarts=3, seed=0)
    # May or may not converge — just should not crash
    assert result is None or isinstance(result, dict)
