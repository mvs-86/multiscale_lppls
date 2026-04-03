"""
Multi-Scale LPPLS Confidence Indicator.

For each endpoint t2, sweeps t1 over a window range (step=2 trading days),
fits LPPLS to each sub-window, applies filters, and computes:
    CI_positive = # qualified fits with B < 0 / total windows
    CI_negative = # qualified fits with B > 0 / total windows

Three scales:
    short:  dt in [30,  90]  -> 30 windows
    medium: dt in [90,  300] -> 105 windows
    long:   dt in [300, 745] -> 223 windows

Outer loop (t2) steps by 5 trading days for weekly resolution.
Parallelized over t2 via joblib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from typing import Dict, List, Tuple

from lppls.model import fit_lppls
from lppls.filters import is_qualified


# Scale definitions: (dt_min, dt_max)
SCALES: Dict[str, Tuple[int, int]] = {
    "short": (30, 90),
    "medium": (90, 300),
    "long": (300, 745),
}

# Number of windows per scale: (dt_max - dt_min) / 2
N_WINDOWS: Dict[str, int] = {
    "short": (90 - 30) // 2,    # 30
    "medium": (300 - 90) // 2,  # 105
    "long": (745 - 300) // 2,   # 223
}


def _fit_single_window(
    y: np.ndarray, t1: int, t2: int, tc_search_extend: float = 0.5
) -> Tuple[dict | None, int, int]:
    """
    Fit LPPLS on the sub-window y[t1:t2+1] and return (fit, t1, t2).
    Times are passed as integer indices into y.
    """
    n = t2 - t1 + 1
    t = np.arange(t1, t2 + 1, dtype=float)
    sub_y = y[t1: t2 + 1]

    if n < 10:
        return None, t1, t2

    dt = t2 - t1
    tc_lo = max(t2 - 60, t2 - tc_search_extend * dt)
    tc_hi = min(t2 + 252, t2 + tc_search_extend * dt)
    if tc_lo >= tc_hi:
        tc_hi = tc_lo + 1.0

    fit = fit_lppls(
        t, sub_y,
        tc_bounds=(tc_lo, tc_hi),
        m_bounds=(0.01, 0.99),
        omega_bounds=(2.0, 15.0),
        n_restarts=3,
        seed=int(t1 + t2),
    )
    return fit, t1, t2


def _compute_ci_for_t2(
    y: np.ndarray,
    t2_idx: int,
    scale: str,
    n_jobs_inner: int = 1,
) -> Tuple[float, float]:
    """
    Compute (CI_positive, CI_negative) for a single endpoint t2_idx at a given scale.

    Parameters
    ----------
    y : full log P/D ratio series as numpy array
    t2_idx : index into y for the end of the window
    scale : one of 'short', 'medium', 'long'
    n_jobs_inner : parallelism for inner loop (usually 1 when outer is already parallel)

    Returns
    -------
    (ci_pos, ci_neg) both in [0, 1]
    """
    dt_min, dt_max = SCALES[scale]
    n_positive = 0
    n_negative = 0
    n_total = 0

    for dt in range(dt_min, dt_max + 1, 2):
        t1_idx = t2_idx - dt
        if t1_idx < 0:
            continue

        fit, t1, t2 = _fit_single_window(y, t1_idx, t2_idx)
        n_total += 1

        if fit is None:
            continue

        if not is_qualified(fit, float(t1), float(t2)):
            continue

        if fit["B"] < 0:
            n_positive += 1
        else:
            n_negative += 1

    if n_total == 0:
        return 0.0, 0.0

    return n_positive / n_total, n_negative / n_total


def compute_ci_country(
    log_pd: np.ndarray,
    dates: pd.DatetimeIndex | None = None,
    scale: str = "short",
    t2_step: int = 5,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Compute multi-scale LPPLS CI for a single country log P/D ratio series.

    Parameters
    ----------
    log_pd : 1-D array of daily log price-dividend ratios
    dates : corresponding date index (optional; if None, uses integer index)
    scale : 'short', 'medium', or 'long'
    t2_step : step size for t2 (5 = weekly resolution from daily data)
    n_jobs : number of parallel jobs (-1 = all cores)

    Returns
    -------
    DataFrame with columns ['date', 'ci_positive', 'ci_negative']
    """
    dt_max = SCALES[scale][1]
    t2_indices = list(range(dt_max, len(log_pd), t2_step))

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_compute_ci_for_t2)(log_pd, t2, scale)
        for t2 in t2_indices
    )

    ci_pos = [r[0] for r in results]
    ci_neg = [r[1] for r in results]

    if dates is not None:
        date_vals = [dates[t2] for t2 in t2_indices]
    else:
        date_vals = t2_indices

    return pd.DataFrame(
        {"date": date_vals, "ci_positive": ci_pos, "ci_negative": ci_neg}
    ).set_index("date")


def compute_all_indicators(
    log_pd_dict: Dict[str, np.ndarray],
    dates_dict: Dict[str, pd.DatetimeIndex] | None = None,
    t2_step: int = 5,
    n_jobs: int = -1,
) -> Dict[str, pd.DataFrame]:
    """
    Compute multi-scale LPPLS CI for all countries and all scales.

    Parameters
    ----------
    log_pd_dict : {country: log_pd_array}
    dates_dict : {country: date_index} (optional)
    t2_step : weekly step (5 trading days)
    n_jobs : parallelism

    Returns
    -------
    Dict mapping country -> DataFrame with 6 columns:
        ci_short_pos, ci_short_neg, ci_medium_pos, ci_medium_neg, ci_long_pos, ci_long_neg
    """
    all_results = {}

    for country, log_pd in log_pd_dict.items():
        dates = dates_dict.get(country) if dates_dict else None
        country_dfs = []
        for scale in ("short", "medium", "long"):
            df = compute_ci_country(log_pd, dates=dates, scale=scale, t2_step=t2_step, n_jobs=n_jobs)
            df = df.rename(columns={
                "ci_positive": f"ci_{scale}_pos",
                "ci_negative": f"ci_{scale}_neg",
            })
            country_dfs.append(df)

        merged = country_dfs[0].join(country_dfs[1], how="outer").join(country_dfs[2], how="outer")
        all_results[country] = merged

    return all_results


def build_predictor_matrix(
    indicator_dict: Dict[str, pd.DataFrame],
    country_prefix: bool = True,
) -> pd.DataFrame:
    """
    Stack per-country indicator DataFrames into a single predictor matrix.

    Parameters
    ----------
    indicator_dict : output of compute_all_indicators
    country_prefix : if True, prefix column names with country name

    Returns
    -------
    DataFrame with 42 (G7) or 72 (G7+BRICS) columns
    """
    frames = []
    for country, df in indicator_dict.items():
        if country_prefix:
            df = df.add_prefix(f"{country}_")
        frames.append(df)

    return pd.concat(frames, axis=1)
