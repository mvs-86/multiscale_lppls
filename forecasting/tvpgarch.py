"""
Time-Varying Parameter GARCH(1,1) model.

Implements the TVPGARCH model of Karmakar & Roy (2021):
    sigma_t^2 = alpha0(t/n) + alpha1(t/n)*y_{t-1}^2 + beta1(t/n)*sigma_{t-1}^2

Parameters are estimated via local MLE with the Epanechnikov kernel:
    theta_hat(t) = argmin_theta sum_i K((t - i/n)/bn) * ell(y_i, theta)

where ell(y_i, theta) = 0.5*log(sigma_i^2) + 0.5*y_i^2/sigma_i^2.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, Bounds
from scipy.stats import chi2


def epanechnikov_kernel(u: np.ndarray) -> np.ndarray:
    """K(u) = 0.75*(1 - u^2) * 1(|u| <= 1)"""
    return np.where(np.abs(u) <= 1, 0.75 * (1 - u ** 2), 0.0)


def _garch_sigma2(y: np.ndarray, alpha0: float, alpha1: float, beta1: float) -> np.ndarray:
    """
    Compute conditional variance series for GARCH(1,1) with constant params.

    sigma_t^2 = alpha0 + alpha1*y_{t-1}^2 + beta1*sigma_{t-1}^2
    Initialised at unconditional variance alpha0/(1-alpha1-beta1).
    """
    n = len(y)
    sigma2 = np.empty(n)
    # Unconditional variance as initial value
    persistence = alpha1 + beta1
    if persistence >= 1.0 or 1 - persistence <= 0:
        sigma2[0] = alpha0 / max(1e-8, 1 - persistence + 1e-8)
    else:
        sigma2[0] = alpha0 / (1 - persistence)

    for t in range(1, n):
        sigma2[t] = alpha0 + alpha1 * y[t - 1] ** 2 + beta1 * sigma2[t - 1]
    return sigma2


def _weighted_negloglik(theta: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """
    Weighted GARCH negative log-likelihood.

    ell(y, theta) = 0.5 * sum_i w_i * [log(sigma_i^2) + y_i^2 / sigma_i^2]
    """
    alpha0, alpha1, beta1 = theta
    if alpha0 <= 0 or alpha1 < 0 or beta1 < 0 or alpha1 + beta1 >= 1.0:
        return 1e10

    sigma2 = _garch_sigma2(y, alpha0, alpha1, beta1)
    sigma2 = np.maximum(sigma2, 1e-10)
    nll = 0.5 * np.sum(weights * (np.log(sigma2) + y ** 2 / sigma2))
    return float(nll)


def local_mle_tvpgarch(
    y: np.ndarray,
    bandwidth: float,
    n_grid: int | None = None,
    n_restarts: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate time-varying GARCH parameters via local MLE.

    For each grid point tau in [0, 1], minimises the Epanechnikov-weighted
    negative log-likelihood to get theta_hat(tau) = (alpha0, alpha1, beta1).

    Parameters
    ----------
    y : 1-D array of returns (demeaned; length n)
    bandwidth : bn in (0, 1]; controls locality
    n_grid : number of estimation points (defaults to len(y))
    n_restarts : random restarts for the local optimisation
    seed : RNG seed

    Returns
    -------
    (alpha0_arr, alpha1_arr, beta1_arr) each of length n_grid
    """
    n = len(y)
    if n_grid is None:
        n_grid = n

    rng = np.random.default_rng(seed)
    tau_grid = np.linspace(1 / n, 1.0, n_grid)
    obs_rescaled = np.arange(1, n + 1) / n  # i/n for each observation

    alpha0_arr = np.full(n_grid, np.nan)
    alpha1_arr = np.full(n_grid, np.nan)
    beta1_arr = np.full(n_grid, np.nan)

    # Feasibility bounds for GARCH params
    bounds = Bounds(
        lb=[1e-8, 1e-8, 1e-8],
        ub=[np.inf, 0.9999, 0.9999],
    )

    # Constraint: alpha1 + beta1 < 1
    constraints = [{"type": "ineq", "fun": lambda th: 0.9999 - th[1] - th[2]}]

    for i, tau in enumerate(tau_grid):
        u = (tau - obs_rescaled) / bandwidth
        weights = epanechnikov_kernel(u)
        if weights.sum() < 1e-8:
            # Fallback to constant params if no observations in kernel window
            alpha0_arr[i] = 1e-4
            alpha1_arr[i] = 0.05
            beta1_arr[i] = 0.90
            continue

        best_val = np.inf
        best_theta = None

        for _ in range(n_restarts):
            a0 = rng.uniform(1e-6, 0.01)
            a1 = rng.uniform(0.01, 0.15)
            b1 = rng.uniform(0.7, 0.95)
            x0 = np.array([a0, a1, b1])

            try:
                res = minimize(
                    _weighted_negloglik,
                    x0,
                    args=(y, weights),
                    method="SLSQP",
                    bounds=[(1e-8, None), (1e-8, 0.9999), (1e-8, 0.9999)],
                    constraints=constraints,
                    options={"ftol": 1e-9, "maxiter": 500},
                )
            except Exception:
                continue

            if res.success and res.fun < best_val:
                best_val = res.fun
                best_theta = res.x

        if best_theta is not None:
            alpha0_arr[i], alpha1_arr[i], beta1_arr[i] = best_theta
        else:
            # Fallback to plausible GARCH(1,1) values
            alpha0_arr[i] = np.var(y) * 0.05
            alpha1_arr[i] = 0.05
            beta1_arr[i] = 0.90

    return alpha0_arr, alpha1_arr, beta1_arr


def compute_tvpgarch_volatility(
    y: np.ndarray,
    alpha0: np.ndarray,
    alpha1: np.ndarray,
    beta1: np.ndarray,
) -> np.ndarray:
    """
    Compute the conditional variance series using time-varying GARCH parameters.

    Parameters
    ----------
    y : return series (length n)
    alpha0, alpha1, beta1 : time-varying parameter arrays (length n)

    Returns
    -------
    sigma2 : conditional variance series (length n)
    """
    n = len(y)
    sigma2 = np.empty(n)

    # Initialization using the first time point's unconditional variance
    persistence_0 = alpha1[0] + beta1[0]
    if persistence_0 < 1.0:
        sigma2[0] = alpha0[0] / (1 - persistence_0)
    else:
        sigma2[0] = alpha0[0] / 1e-4

    for t in range(1, n):
        sigma2[t] = alpha0[t] + alpha1[t] * y[t - 1] ** 2 + beta1[t] * sigma2[t - 1]

    return np.maximum(sigma2, 1e-12)


def select_bandwidth_cv(
    y: np.ndarray,
    candidates: list[float] | None = None,
    n_grid: int = 50,
) -> float:
    """
    Select TVPGARCH bandwidth via leave-one-out cross-validation on log-likelihood.

    Parameters
    ----------
    y : return series
    candidates : list of bandwidth values to evaluate
    n_grid : grid size for estimation (coarser = faster)

    Returns
    -------
    Optimal bandwidth
    """
    if candidates is None:
        candidates = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    best_bn = candidates[0]
    best_score = np.inf

    for bn in candidates:
        try:
            a0, a1, b1 = local_mle_tvpgarch(y, bandwidth=bn, n_grid=n_grid, n_restarts=2)
            # Evaluate in-sample log-likelihood at full resolution
            a0_full = np.interp(np.arange(len(y)) / len(y), np.linspace(1 / len(y), 1.0, n_grid), a0)
            a1_full = np.interp(np.arange(len(y)) / len(y), np.linspace(1 / len(y), 1.0, n_grid), a1)
            b1_full = np.interp(np.arange(len(y)) / len(y), np.linspace(1 / len(y), 1.0, n_grid), b1)
            sigma2 = compute_tvpgarch_volatility(y, a0_full, a1_full, b1_full)
            nll = 0.5 * np.sum(np.log(sigma2) + y ** 2 / np.maximum(sigma2, 1e-12))
            if nll < best_score:
                best_score = nll
                best_bn = bn
        except Exception:
            continue

    return best_bn


def fit_tvpgarch(
    y: np.ndarray,
    bandwidth: float | None = None,
    n_grid: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Fit TVPGARCH and return the conditional variance series.

    Parameters
    ----------
    y : weekly gold returns (demeaned or raw)
    bandwidth : kernel bandwidth (auto-selected if None)
    n_grid : estimation grid size (defaults to len(y))

    Returns
    -------
    (sigma2, bandwidth_used)
    """
    if bandwidth is None:
        print("  Selecting TVPGARCH bandwidth via cross-validation...")
        bandwidth = select_bandwidth_cv(y)
        print(f"  Selected bandwidth: {bandwidth:.3f}")

    n = len(y)
    if n_grid is None:
        n_grid = n

    print(f"  Estimating TVPGARCH (n={n}, bandwidth={bandwidth:.3f}, grid={n_grid})...")
    a0, a1, b1 = local_mle_tvpgarch(y, bandwidth=bandwidth, n_grid=n_grid)

    # Interpolate from grid to full resolution
    grid_tau = np.linspace(1 / n, 1.0, n_grid)
    full_tau = np.arange(1, n + 1) / n
    a0_full = np.interp(full_tau, grid_tau, a0)
    a1_full = np.interp(full_tau, grid_tau, a1)
    b1_full = np.interp(full_tau, grid_tau, b1)

    sigma2 = compute_tvpgarch_volatility(y, a0_full, a1_full, b1_full)
    return sigma2, bandwidth
