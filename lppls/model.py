"""
LPPLS model fitting.

Implements the Filimonov-Sornette (2013) reparametrization:
    E[ln p(t)] = A + B*f + C1*g + C2*h
where:
    f = (tc - t)^m
    g = (tc - t)^m * cos(omega * ln(tc - t))
    h = (tc - t)^m * sin(omega * ln(tc - t))

Linear params {A, B, C1, C2} are solved analytically via 4x4 normal equations.
Nonlinear params {tc, m, omega} are estimated via SLSQP.
"""

import numpy as np
from scipy.optimize import minimize


def lppls_basis(t: np.ndarray, tc: float, m: float, omega: float) -> tuple:
    """
    Compute the three LPPLS basis vectors f, g, h.

    Parameters
    ----------
    t : array of observation times (numeric, e.g., integer indices)
    tc : critical time
    m : power-law exponent
    omega : log-periodic angular frequency

    Returns
    -------
    (f, g, h) : each an array of length len(t)
    """
    dt = tc - t
    if np.any(dt <= 0):
        raise ValueError("tc must be strictly greater than all observation times")
    f = dt ** m
    log_dt = np.log(dt)
    g = f * np.cos(omega * log_dt)
    h = f * np.sin(omega * log_dt)
    return f, g, h


def solve_linear_params(
    t: np.ndarray, y: np.ndarray, tc: float, m: float, omega: float
) -> tuple:
    """
    Solve for linear parameters {A, B, C1, C2} given fixed nonlinear params.

    Uses the 4x4 normal equations (eq. 6 in the paper):
        M @ [A, B, C1, C2]^T = rhs

    Returns
    -------
    (A, B, C1, C2, ssr) : linear params and sum of squared residuals
    """
    f, g, h = lppls_basis(t, tc, m, omega)
    N = len(t)

    # Build 4x4 matrix and RHS vector
    ones = np.ones(N)
    basis = np.stack([ones, f, g, h], axis=1)  # (N, 4)

    M = basis.T @ basis          # (4, 4)
    rhs = basis.T @ y            # (4,)

    try:
        params, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None, None, None, None, np.inf

    A, B, C1, C2 = params
    residuals = y - (A + B * f + C1 * g + C2 * h)
    ssr = np.dot(residuals, residuals)
    return A, B, C1, C2, ssr


def _cost(nonlinear_params: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    """Profiled cost F1(tc, m, omega) for use with scipy.optimize."""
    tc, m, omega = nonlinear_params
    try:
        _, _, _, _, ssr = solve_linear_params(t, y, tc, m, omega)
    except (ValueError, RuntimeWarning):
        return np.inf
    return ssr if np.isfinite(ssr) else np.inf


def fit_lppls(
    t: np.ndarray,
    y: np.ndarray,
    tc_bounds: tuple,
    m_bounds: tuple = (0.01, 0.99),
    omega_bounds: tuple = (2.0, 15.0),
    n_restarts: int = 5,
    seed: int = 42,
) -> dict:
    """
    Fit the LPPLS model to log price series y observed at times t.

    Uses SLSQP with multiple random restarts to avoid local minima.

    Parameters
    ----------
    t : 1-D array of time indices (e.g., 0, 1, 2, ...)
    y : 1-D array of log prices / log P-D ratios
    tc_bounds : (tc_min, tc_max) bounds for critical time
    m_bounds : bounds for power-law exponent (default [0.01, 0.99])
    omega_bounds : bounds for log-periodic frequency (default [2, 15])
    n_restarts : number of random starting points
    seed : random seed for reproducibility

    Returns
    -------
    dict with keys: tc, m, omega, A, B, C1, C2, ssr, success
    Returns None if all restarts fail.
    """
    rng = np.random.default_rng(seed)
    bounds = [tc_bounds, m_bounds, omega_bounds]

    best_ssr = np.inf
    best_result = None

    for _ in range(n_restarts):
        tc0 = rng.uniform(tc_bounds[0], tc_bounds[1])
        m0 = rng.uniform(m_bounds[0], m_bounds[1])
        omega0 = rng.uniform(omega_bounds[0], omega_bounds[1])
        x0 = np.array([tc0, m0, omega0])

        try:
            res = minimize(
                _cost,
                x0,
                args=(t, y),
                method="SLSQP",
                bounds=bounds,
                options={"ftol": 1e-10, "maxiter": 1000},
            )
        except Exception:
            continue

        if res.success and res.fun < best_ssr:
            best_ssr = res.fun
            best_result = res

    if best_result is None:
        return None

    tc, m, omega = best_result.x
    A, B, C1, C2, ssr = solve_linear_params(t, y, tc, m, omega)
    if A is None:
        return None

    return {
        "tc": tc,
        "m": m,
        "omega": omega,
        "A": A,
        "B": B,
        "C1": C1,
        "C2": C2,
        "ssr": ssr,
        "success": True,
    }


def generate_lppls_series(
    tc: float,
    m: float,
    omega: float,
    A: float,
    B: float,
    C1: float,
    C2: float,
    t: np.ndarray,
    noise_std: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Generate a synthetic LPPLS log-price series (for testing)."""
    f, g, h = lppls_basis(t, tc, m, omega)
    y = A + B * f + C1 * g + C2 * h
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        y += rng.normal(0, noise_std, size=len(t))
    return y
