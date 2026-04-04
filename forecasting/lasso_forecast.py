"""
LASSO-augmented AR(1) forecasting with block-mean residual correction.

Implements:
  Model 1: y_t = a0 + a1*y_{t-1} + e_t  (AR(1) benchmark, OLS)
  Model 2: y_t = a0 + a1*y_{t-1} + sum_j beta_j*x_{t,j} + e_t  (LASSO, all params penalized)

Multi-step forecasts use the block-mean residual correction of Karmakar et al. (2021a):
    final_forecast = mean(y_hat_{T+1..T+h}) + mean(block_residuals_h)

Evaluation: Clark-West (CW) test for nested model comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, Lasso
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# AR(1) benchmark
# ---------------------------------------------------------------------------

def fit_ar1(y: np.ndarray) -> tuple[float, float]:
    """
    Fit AR(1) by OLS: y_t = a0 + a1*y_{t-1} + e_t.

    Returns (a0, a1).
    """
    y_lag = y[:-1]
    y_cur = y[1:]
    X = np.column_stack([np.ones(len(y_lag)), y_lag])
    coeffs, _, _, _ = np.linalg.lstsq(X, y_cur, rcond=None)
    return float(coeffs[0]), float(coeffs[1])


def ar1_iterate_forecast(y_last: float, a0: float, a1: float, h: int) -> np.ndarray:
    """
    Produce h-step iterated AR(1) forecasts starting from y_last.

    Returns array of length h: [y_hat_{T+1}, ..., y_hat_{T+h}].
    """
    forecasts = np.empty(h)
    prev = y_last
    for k in range(h):
        forecasts[k] = a0 + a1 * prev
        prev = forecasts[k]
    return forecasts


# ---------------------------------------------------------------------------
# LASSO helpers
# ---------------------------------------------------------------------------

def _build_design_matrix(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build LASSO design matrix [1, y_{t-1}, x_{t,1}, ..., x_{t,p}].

    Note: intercept is included as a column so it gets penalized.

    Parameters
    ----------
    y : target series of length T
    X : predictor matrix of shape (T, p); row t corresponds to same time as y[t]

    Returns
    -------
    (Z, target) where Z has shape (T-1, 2+p) and target has length T-1
    """
    T = len(y)
    y_lag = y[:-1].reshape(-1, 1)        # (T-1, 1)
    ones = np.ones((T - 1, 1))           # intercept column
    X_t = X[1:, :]                       # align X to t=1..T-1

    Z = np.hstack([ones, y_lag, X_t])    # (T-1, 2+p)
    target = y[1:]                        # y_t for t=1..T-1
    return Z, target


def _lasso_1se_alpha(cv_model: LassoCV) -> float:
    """
    Return the largest alpha (most regularized) within 1 SE of the minimum CV error.
    This mimics R's cv.glmnet lambda.1se.
    """
    mean_errors = cv_model.mse_path_.mean(axis=1)  # mean over folds
    std_errors = cv_model.mse_path_.std(axis=1)    # std over folds
    n_folds = cv_model.mse_path_.shape[1]
    std_errors_corrected = std_errors / np.sqrt(n_folds)

    # Index of minimum CV error
    idx_min = np.argmin(mean_errors)
    threshold = mean_errors[idx_min] + std_errors_corrected[idx_min]

    # alphas are sorted in decreasing order in sklearn LassoCV
    alphas = cv_model.alphas_
    candidates = alphas[mean_errors <= threshold]
    if len(candidates) == 0:
        return alphas[idx_min]
    return candidates.max()  # largest alpha (most regularized) meeting threshold


def fit_lasso_model(
    y: np.ndarray,
    X: np.ndarray,
    cv_folds: int = 10,
    max_iter: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """
    Fit the LASSO-augmented AR(1) with lambda.1se selection.

    Parameters
    ----------
    y : target series (length T)
    X : predictor matrix (T x p); lag-aligned externally
    cv_folds : number of CV folds
    max_iter : max LASSO iterations

    Returns
    -------
    (coefficients, alpha_1se) where coefficients[0]=a0, [1]=a1, [2:]=betas
    """
    Z, target = _build_design_matrix(y, X)

    # LassoCV with fit_intercept=False because intercept is included in Z
    cv_model = LassoCV(
        cv=cv_folds,
        fit_intercept=False,
        max_iter=max_iter,
        random_state=seed,
        n_jobs=1,
    )
    cv_model.fit(Z, target)

    # Re-fit with lambda.1se
    alpha_1se = _lasso_1se_alpha(cv_model)
    lasso = Lasso(alpha=alpha_1se, fit_intercept=False, max_iter=max_iter)
    lasso.fit(Z, target)

    return lasso.coef_, alpha_1se


def lasso_predict(y: np.ndarray, X: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Compute in-sample fitted values using LASSO coefficients.

    coeffs = [a0, a1, beta_1, ..., beta_p]
    fitted[t] = a0 + a1*y[t-1] + sum_j beta_j * X[t, j]  for t=1..T-1

    Returns fitted values of length T-1.
    """
    Z, _ = _build_design_matrix(y, X)
    return Z @ coeffs


def lasso_iterate_forecast(
    y_last: float,
    X_last: np.ndarray,
    coeffs: np.ndarray,
    h: int,
) -> np.ndarray:
    """
    Produce h-step iterated LASSO forecasts.

    Assumes X (bubble indicators) are constant after T (no update).

    Parameters
    ----------
    y_last : last observed value y_T
    X_last : last row of predictor matrix (1-D, length p)
    coeffs : LASSO coefficients [a0, a1, b_1, ..., b_p]
    h : forecast horizon

    Returns
    -------
    array of length h: [y_hat_{T+1}, ..., y_hat_{T+h}]
    """
    a0 = coeffs[0]
    a1 = coeffs[1]
    betas = coeffs[2:]

    forecasts = np.empty(h)
    prev = y_last
    for k in range(h):
        forecasts[k] = a0 + a1 * prev + np.dot(betas, X_last)
        prev = forecasts[k]
    return forecasts


# ---------------------------------------------------------------------------
# Block-mean residual correction
# ---------------------------------------------------------------------------

def block_mean_correction(residuals: np.ndarray, h: int) -> float:
    """
    Compute the block-mean residual correction term.

    Forms non-overlapping blocks of size h from in-sample residuals,
    computes the mean of each block, then returns the grand mean.

    Parameters
    ----------
    residuals : in-sample LASSO residuals (e_hat_t = y_t - y_hat_t)
    h : block size (= forecast horizon)

    Returns
    -------
    mean of block means (scalar correction to add to h-step forecast)
    """
    n_blocks = len(residuals) // h
    if n_blocks == 0:
        return float(np.mean(residuals))

    trimmed = residuals[:n_blocks * h]
    blocks = trimmed.reshape(n_blocks, h)
    block_means = blocks.mean(axis=1)
    return float(block_means.mean())


# ---------------------------------------------------------------------------
# Expanding-window forecasting experiment
# ---------------------------------------------------------------------------

def expanding_window_forecast(
    y: np.ndarray,
    X: np.ndarray | None,
    h: int,
    min_train: int = 100,
    cv_folds: int = 10,
) -> pd.DataFrame:
    """
    Produce expanding-window out-of-sample forecasts for both AR(1) and LASSO models.

    At each step T, train on y[0:T], forecast the h-step mean (y[T:T+h].mean()).

    Parameters
    ----------
    y : full return series (1-D, length N)
    X : predictor matrix (N x p) or None (AR(1) only)
    h : forecast horizon (number of periods to aggregate)
    min_train : minimum training window size
    cv_folds : CV folds for LASSO

    Returns
    -------
    DataFrame with columns: T, actual, ar1_forecast, lasso_forecast (if X is not None)
    """
    N = len(y)
    records = []

    for T in range(min_train, N - h + 1):
        y_train = y[:T]
        actual = float(y[T:T + h].mean())

        # ---- AR(1) ----
        a0, a1 = fit_ar1(y_train)
        ar1_preds = ar1_iterate_forecast(y_train[-1], a0, a1, h)
        ar1_fcst = float(ar1_preds.mean())

        row = {"T": T, "actual": actual, "ar1_forecast": ar1_fcst}

        # ---- LASSO ----
        if X is not None:
            X_train = X[:T, :]
            try:
                coeffs, _ = fit_lasso_model(y_train, X_train, cv_folds=cv_folds)
                # In-sample residuals for block-mean correction
                fitted = lasso_predict(y_train, X_train, coeffs)
                residuals = y_train[1:] - fitted  # length T-1
                correction = block_mean_correction(residuals, h)
                # h-step forecast
                lasso_preds = lasso_iterate_forecast(y_train[-1], X[T - 1, :], coeffs, h)
                lasso_fcst = float(lasso_preds.mean()) + correction
            except Exception:
                lasso_fcst = ar1_fcst  # fallback

            row["lasso_forecast"] = lasso_fcst

        records.append(row)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Clark-West test
# ---------------------------------------------------------------------------

def clark_west_test(
    actual: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
) -> tuple[float, float]:
    """
    Clark-West (2007) test for equal predictive ability between nested models.

    H0: Model 1 (small/benchmark) is as good as Model 2 (large/LASSO).
    H1 (one-sided): Model 2 significantly outperforms Model 1.

    CW statistic: f_hat_t = (y_t - f1_t)^2 - [(y_t - f2_t)^2 - (f1_t - f2_t)^2]

    Regress f_hat on a constant; one-sided t-test that the constant > 0.

    Parameters
    ----------
    actual : realised values
    f1 : AR(1) forecasts (benchmark)
    f2 : LASSO forecasts (augmented)

    Returns
    -------
    (CW_statistic, p_value) — p-value < 0.10 means Model 2 beats Model 1
    """
    e1 = actual - f1
    e2 = actual - f2
    f_hat = e1 ** 2 - (e2 ** 2 - (f1 - f2) ** 2)

    n = len(f_hat)
    mean_fhat = np.mean(f_hat)
    se = np.std(f_hat, ddof=1) / np.sqrt(n)

    if se == 0:
        if mean_fhat > 0:
            return np.inf, 0.0
        elif mean_fhat < 0:
            return -np.inf, 1.0
        else:
            return 0.0, 0.5

    t_stat = mean_fhat / se

    # One-sided p-value (upper tail): P(t > t_stat)
    from scipy.stats import t as t_dist
    p_value = 1 - t_dist.cdf(t_stat, df=n - 1)

    return float(t_stat), float(p_value)


def run_forecasting_experiment(
    y: np.ndarray,
    X: np.ndarray | None,
    horizons: list[int] = (1, 4, 8, 12),
    min_train: int = 100,
) -> pd.DataFrame:
    """
    Run the full expanding-window forecasting experiment across multiple horizons.

    Returns a summary DataFrame with Clark-West p-values per horizon.
    """
    rows = []
    for h in horizons:
        results = expanding_window_forecast(y, X, h=h, min_train=min_train)

        if len(results) == 0 or "actual" not in results.columns:
            rows.append({"h": h, "n_forecasts": 0})
            continue

        actual = results["actual"].values
        ar1_fcst = results["ar1_forecast"].values

        row = {"h": h, "n_forecasts": len(results)}

        if X is not None and "lasso_forecast" in results.columns:
            lasso_fcst = results["lasso_forecast"].values
            cw_stat, cw_pval = clark_west_test(actual, ar1_fcst, lasso_fcst)
            row["cw_stat"] = cw_stat
            row["cw_pval"] = cw_pval

        rows.append(row)

    return pd.DataFrame(rows)
