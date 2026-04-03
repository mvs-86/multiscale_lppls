"""
Data preprocessing pipeline.

Converts daily series to weekly, computes log returns, and aligns
gold returns with LPPLS bubble indicator predictors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_to_weekly(
    series: pd.Series,
    method: str = "mean",
    min_days: int = 3,
) -> pd.Series:
    """
    Aggregate a daily series to weekly frequency.

    Parameters
    ----------
    series : daily pd.Series with DatetimeIndex
    method : 'mean' (average over week) or 'last' (end-of-week close)
    min_days : minimum trading days in a week to include; otherwise NaN

    Returns
    -------
    Weekly pd.Series (indexed by week-end date)
    """
    weekly = series.resample("W-FRI")
    if method == "mean":
        result = weekly.mean()
    elif method == "last":
        result = weekly.last()
    else:
        raise ValueError(f"method must be 'mean' or 'last', got '{method}'")

    # Drop weeks with fewer than min_days observations
    counts = series.resample("W-FRI").count()
    result[counts < min_days] = np.nan
    return result.dropna()


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns: y_t = ln(P_t / P_{t-1}).

    Parameters
    ----------
    prices : price series (any frequency)

    Returns
    -------
    pd.Series of log returns (one observation shorter)
    """
    return np.log(prices / prices.shift(1)).dropna()


def compute_log_pd_ratio(
    price: pd.Series,
    dividend: pd.Series,
) -> pd.Series:
    """
    Compute log price-dividend ratio: ln(P_t / D_t).

    Parameters
    ----------
    price : price series
    dividend : dividend series (same frequency)

    Returns
    -------
    pd.Series of log(P/D)
    """
    aligned_p, aligned_d = price.align(dividend, join="inner")
    return np.log(aligned_p / aligned_d.clip(lower=1e-8))


def align_gold_and_indicators(
    gold_returns: pd.Series,
    indicator_matrix: pd.DataFrame,
    lag: int = 1,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Align weekly gold returns with LPPLS bubble indicators.

    Applies a lag to the indicators (predictors must be known before
    the forecast target) and intersects the date ranges.

    Parameters
    ----------
    gold_returns : weekly gold log returns, DatetimeIndex
    indicator_matrix : weekly DataFrame of LPPLS-CI predictors, DatetimeIndex
    lag : number of periods to lag the predictors (default 1)

    Returns
    -------
    (y, X) : aligned series and DataFrame, same DatetimeIndex
    """
    X_lagged = indicator_matrix.shift(lag)
    y, X = gold_returns.align(X_lagged, join="inner")
    # Drop any rows with NaN
    mask = y.notna() & X.notna().all(axis=1)
    return y[mask], X[mask]


def prepare_weekly_log_pd(
    daily_log_pd: pd.Series,
    method: str = "mean",
) -> pd.Series:
    """
    Convert daily log P/D ratio to weekly (for LPPLS input).

    The LPPLS is applied to the daily series directly (trading-day indexed),
    so this function is primarily for display/alignment purposes.
    """
    return daily_to_weekly(daily_log_pd, method=method)


def resample_indicators_to_weekly(
    indicator_dict: dict[str, pd.DataFrame],
    gold_weekly_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Reindex all country indicator DataFrames to match the gold weekly index.
    Uses forward-fill for any missing weeks.

    Returns a single predictor DataFrame with all country-scale-sign columns.
    """
    import pandas as pd
    from lppls.confidence_indicator import build_predictor_matrix

    predictor_matrix = build_predictor_matrix(indicator_dict)

    # Reindex to gold weekly dates
    predictor_matrix = predictor_matrix.reindex(gold_weekly_index, method="ffill")
    return predictor_matrix
